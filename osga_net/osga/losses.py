"""Loss functions for OSGA-Net (backward compatible with legacy calls + E4/E5 & Step 4 loss normalization)."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def soft_labels(target: torch.Tensor, bins: torch.Tensor, sigma: float = 6.0) -> torch.Tensor:
    w = torch.exp(-((bins.unsqueeze(0) - target.unsqueeze(1)) ** 2) / (2.0 * float(sigma) ** 2))
    return w / w.sum(1, keepdim=True).clamp_min(1e-12)


def soft_labels_adaptive(
    target: torch.Tensor,
    bins: torch.Tensor,
    sigma_min: float = 2.5,
    sigma_max: float = 6.0,
    age_lo: float = 24.0,
    age_hi: float = 180.0,
) -> torch.Tensor:
    """Age-adaptive Gaussian soft labels: narrower sigma for rapidly developing infants,
    smoothly widening toward sigma_max in adolescence."""
    frac = ((target.float() - float(age_lo)) / max(1.0, float(age_hi - age_lo))).clamp(0.0, 1.0)
    sig = float(sigma_min) + frac * (float(sigma_max) - float(sigma_min))
    w = torch.exp(-((bins.unsqueeze(0) - target.unsqueeze(1)) ** 2) / (2.0 * sig.unsqueeze(1) ** 2))
    return w / w.sum(1, keepdim=True).clamp_min(1e-12)


def emd_ordinal_loss(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    """Squared Earth Mover's Distance (Cramer / W2^2) over the 228 ordinal bone-age CDF bins,
    scaled by 1/12 (years scale) for clean parity alongside KL divergence."""
    cdf_pred = torch.softmax(logits.float(), dim=-1).cumsum(dim=-1)
    cdf_true = target_probs.float().cumsum(dim=-1)
    return ((cdf_pred - cdf_true) ** 2).sum(dim=-1).mean() / 12.0


def heatmap_loss(
    heat: torch.Tensor | None,
    target: torch.Tensor,
    valid: torch.Tensor,
    norm: str = "mean",
) -> torch.Tensor:
    """Masked heatmap MSE loss.

    norm:
      - "mean" (original default): average squared error over (H, W) pixels per node, then mean over valid nodes.
      - "mean_all": explicit global mean squared error over valid-masked tensor divided by (B * K * H * W)
                    (shown only for controlled Phase 5 diagnostics; dilutes by both H*W and masked channels).
      - "sum_hw": sum squared error over (H, W) pixels per node (removes 1/(H*W) dilution of sparse Gaussian targets),
                  then mean over valid nodes.
      - "sum_hw_ref48": pixel-summed per node rescaled by (48*48)/(H*W), keeping gradient scale invariant across
                        384px (48x48), 512px (64x64), and 576px (72x72) resolutions.
    """
    if heat is None or valid.sum() <= 0:
        return torch.zeros((), device=target.device)
    if heat.shape[-2:] != target.shape[-2:]:
        heat = F.interpolate(heat, size=target.shape[-2:], mode="bilinear", align_corners=False)
    sq = (heat.float() - target) ** 2
    if norm == "mean":
        per = sq.mean((2, 3))  # B, K
        return (per * valid).sum() / valid.sum().clamp_min(1.0)
    if norm == "mean_all":
        b, k, h, w = sq.shape
        return (sq * valid.unsqueeze(-1).unsqueeze(-1)).sum() / float(max(1, b * k * h * w))
    if norm == "sum_hw":
        per = sq.sum((2, 3))   # B, K
        return (per * valid).sum() / valid.sum().clamp_min(1.0)
    if norm == "sum_hw_ref48":
        _, _, h, w = sq.shape
        scale = (48.0 * 48.0) / float(max(1, h * w))
        per = sq.sum((2, 3)) * scale
        return (per * valid).sum() / valid.sum().clamp_min(1.0)
    raise ValueError(f"Unsupported heatmap loss norm '{norm}'; expected 'mean', 'mean_all', 'sum_hw', or 'sum_hw_ref48'")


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
    heat_loss_norm: str = "mean",
    emd_weight: float = 0.0,
    adaptive_sigma: bool = False,
    sigma_min: float = 2.5,
    sigma_max: float = 6.0,
):
    """Stage 1: masked heatmap (+ optional masked coordinate) loss.

    Stage 2:
      L = kl_weight * L_KL + emd_weight * L_EMD + age_loss_weight * L_age + lam * L_heatmap + coord_weight * L_coord
    Every loss component is returned separately in `parts` for transparent per-epoch logging.
    """
    hm = heatmap_loss(out.get("heat"), batch["heat"], batch["heat_valid"], norm=heat_loss_norm)
    coord_term = (
        landmark_coord_loss(out.get("coords"), batch.get("lm_coords"), batch["heat_valid"])
        if coord_weight > 0 and batch.get("lm_coords") is not None
        else torch.zeros((), device=batch["heat"].device)
    )
    if stage == 1:
        loss = hm + coord_weight * coord_term
        return loss, {"heat": float(hm.item()), "coord": float(coord_term.item()), "main": 0.0, "age": 0.0, "emd": 0.0}

    age_term = torch.zeros((), device=batch["age"].device)
    emd_term = torch.zeros((), device=batch["age"].device)
    if "logits" in out:
        sl = (
            soft_labels_adaptive(batch["age"], model.bins, sigma_min=sigma_min, sigma_max=sigma_max)
            if adaptive_sigma
            else soft_labels(batch["age"], model.bins, sigma)
        )
        main = F.kl_div(F.log_softmax(out["logits"].float(), -1), sl, reduction="batchmean")
        if emd_weight > 0:
            emd_term = emd_ordinal_loss(out["logits"], sl)
        if age_loss_weight > 0 and "pred" in out:
            age_term = age_regression_loss(out["pred"], batch["age"], loss_type=age_loss_type, beta=smooth_l1_beta)
    else:
        main = F.l1_loss(out["pred"], batch["age"]) / 12.0

    loss = kl_weight * main + emd_weight * emd_term + age_loss_weight * age_term + lam * hm + coord_weight * coord_term
    return loss, {
        "main": float(main.item()),
        "emd": float(emd_term.item()),
        "age": float(age_term.item()),
        "heat": float(hm.item()),
        "coord": float(coord_term.item()),
    }
