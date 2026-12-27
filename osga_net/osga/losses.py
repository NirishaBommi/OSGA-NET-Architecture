"""Loss functions for OSGA-Net (backward compatible with legacy calls + E4/E5 hybrid experiments)."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def soft_labels(target: torch.Tensor, bins: torch.Tensor, sigma: float = 6.0) -> torch.Tensor:
    w = torch.exp(-((bins.unsqueeze(0) - target.unsqueeze(1)) ** 2) / (2.0 * float(sigma) ** 2))
    return w / w.sum(1, keepdim=True).clamp_min(1e-12)


def heatmap_loss(heat: torch.Tensor | None, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if heat is None or valid.sum() <= 0:
        return torch.zeros((), device=target.device)
    if heat.shape[-2:] != target.shape[-2:]:
        heat = F.interpolate(heat, size=target.shape[-2:], mode="bilinear", align_corners=False)
    per = ((heat.float() - target) ** 2).mean((2, 3))  # B, K
    return (per * valid).sum() / valid.sum().clamp_min(1.0)


def landmark_coord_loss(
    coords: torch.Tensor | None,
    target_coords: torch.Tensor | None,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Masked Smooth-L1 loss on soft-argmax normalized coordinates (excludes v=0 landmarks)."""
    if coords is None or target_coords is None or valid.sum() <= 0:
        return torch.zeros((), device=valid.device)
    per = F.smooth_l1_loss(coords.float(), target_coords.float(), beta=0.02, reduction="none").sum(-1)  # B, K
    return (per * valid).sum() / valid.sum().clamp_min(1.0)


def age_regression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "smooth_l1",
    beta: float = 2.0,
) -> torch.Tensor:
    """Direct regression loss on expected age (in years, i.e., months / 12.0 for scale parity with KL)."""
    if loss_type == "l1":
        return F.l1_loss(pred.float(), target.float()) / 12.0
    if loss_type == "smooth_l1":
        return F.smooth_l1_loss(pred.float(), target.float(), beta=float(beta)) / 12.0
    raise ValueError(f"Unsupported age_loss_type '{loss_type}'; expected 'smooth_l1' or 'l1'")


def total_loss(
    out: dict,
    batch: dict,
    model: torch.nn.Module,
    lam: float = 0.3,
    sigma: float = 6.0,
    stage: int = 2,
    kl_weight: float = 1.0,
    coord_weight: float = 0.0,
    age_loss_weight: float = 0.0,
    age_loss_type: str = "smooth_l1",
    smooth_l1_beta: float = 2.0,
):
    """Stage 1: masked heatmap (+ optional masked coordinate) loss.

    Stage 2:
      L = kl_weight * L_KL + age_loss_weight * L_age + lam * L_heatmap + coord_weight * L_coord
    Every loss component is returned separately in `parts` for transparent per-epoch logging.
    """
    hm = heatmap_loss(out.get("heat"), batch["heat"], batch["heat_valid"])
    coord_term = (
        landmark_coord_loss(out.get("coords"), batch.get("lm_coords"), batch["heat_valid"])
        if coord_weight > 0 and batch.get("lm_coords") is not None
        else torch.zeros((), device=batch["heat"].device)
    )
    if stage == 1:
        loss = hm + coord_weight * coord_term
        return loss, {"heat": float(hm.item()), "coord": float(coord_term.item()), "main": 0.0, "age": 0.0}

    age_term = torch.zeros((), device=batch["age"].device)
    if "logits" in out:
        sl = soft_labels(batch["age"], model.bins, sigma)
        main = F.kl_div(F.log_softmax(out["logits"].float(), -1), sl, reduction="batchmean")
        if age_loss_weight > 0 and "pred" in out:
            age_term = age_regression_loss(out["pred"], batch["age"], loss_type=age_loss_type, beta=smooth_l1_beta)
    else:
        main = F.l1_loss(out["pred"], batch["age"]) / 12.0

    loss = kl_weight * main + age_loss_weight * age_term + lam * hm + coord_weight * coord_term
    return loss, {
        "main": float(main.item()),
        "age": float(age_term.item()),
        "heat": float(hm.item()),
        "coord": float(coord_term.item()),
    }
