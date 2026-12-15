import torch
import torch.nn.functional as F


def soft_labels(target, bins, sigma=6.0):
    w = torch.exp(-((bins.unsqueeze(0) - target.unsqueeze(1)) ** 2) / (2 * sigma ** 2))
    return w / w.sum(1, keepdim=True)


def heatmap_loss(heat, target, valid):
    if heat is None:
        return torch.zeros((), device=target.device)
    if valid.sum() <= 0:
        return torch.zeros((), device=target.device)
    if heat.shape[-2:] != target.shape[-2:]:
        heat = F.interpolate(heat, size=target.shape[-2:], mode="bilinear", align_corners=False)
    per = ((heat.float() - target) ** 2).mean((2, 3))             # B,K
    return (per * valid).sum() / valid.sum().clamp_min(1.0)


def landmark_coord_loss(coords, target_coords, valid):
    """Masked Smooth-L1 loss on soft-argmax normalized coordinates (optional coordinate supervision)."""
    if coords is None or target_coords is None or valid.sum() <= 0:
        return torch.zeros((), device=valid.device)
    per = F.smooth_l1_loss(coords.float(), target_coords.float(), beta=0.02, reduction="none").sum(-1)  # B,K
    return (per * valid).sum() / valid.sum().clamp_min(1.0)


def total_loss(out, batch, model, lam=0.3, sigma=6.0, stage=2, kl_weight=1.0, coord_weight=0.0):
    """Stage 1: masked heatmap (+ optional coordinate) loss.
    Stage 2: kl_weight * KL(soft label || p) + lam * heatmap + coord_weight * coord_loss."""
    hm = heatmap_loss(out.get("heat"), batch["heat"], batch["heat_valid"])
    coord_term = (
        landmark_coord_loss(out.get("coords"), batch.get("lm_coords"), batch["heat_valid"])
        if coord_weight > 0 and batch.get("lm_coords") is not None
        else torch.zeros((), device=batch["heat"].device)
    )
    if stage == 1:
        loss = hm + coord_weight * coord_term
        return loss, {"heat": hm.item(), "coord": coord_term.item()}
    if "logits" in out:
        sl = soft_labels(batch["age"], model.bins, sigma)
        main = F.kl_div(F.log_softmax(out["logits"].float(), -1), sl, reduction="batchmean")
    else:
        main = F.l1_loss(out["pred"], batch["age"]) / 12.0
    loss = kl_weight * main + lam * hm + coord_weight * coord_term
    return loss, {"main": main.item(), "heat": hm.item(), "coord": coord_term.item()}
