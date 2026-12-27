"""Shared train/eval loop helpers including ModelEMA and Test-Time Augmentation (TTA)."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


class ModelEMA:
    """Exponential Moving Average of trainable parameters/buffers for lower validation variance."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def to_device(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def forward(model, b):
    return model(b["img"], b["male"], b["chron"], b["chron_mask"])


def _rotate_batch_tensor(img: torch.Tensor, angle_deg: float, scale: float = 1.0) -> torch.Tensor:
    if abs(angle_deg) < 1e-4 and abs(scale - 1.0) < 1e-4:
        return img
    rad = np.deg2rad(angle_deg)
    c, s = float(np.cos(rad) / scale), float(np.sin(rad) / scale)
    B = img.shape[0]
    theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], device=img.device, dtype=img.dtype).unsqueeze(0).expand(B, -1, -1)
    grid = F.affine_grid(theta, size=img.size(), align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _tta_views(tta: str) -> list[tuple[bool, float, float]]:
    """List of (hflip, angle_deg, scale) transforms for deterministic TTA."""
    mode = str(tta or "none").lower()
    if mode == "none":
        return [(False, 0.0, 1.0)]
    if mode == "flip":
        return [(False, 0.0, 1.0), (True, 0.0, 1.0)]
    if mode == "full":
        return [
            (False, 0.0, 1.0),
            (True, 0.0, 1.0),
            (False, -5.0, 1.0),
            (False, 5.0, 1.0),
            (False, 0.0, 0.95),
            (False, 0.0, 1.05),
        ]
    raise ValueError(f"Unsupported TTA mode '{tta}'; expected 'none', 'flip', or 'full'")


@torch.no_grad()
def predict_loader(model, loader, dev, amp=False, return_probs: bool = False, tta: str = "none"):
    model.eval()
    views = _tta_views(tta)
    rows = []
    prob_chunks = []
    bins_np = None
    for b in loader:
        b = to_device(b, dev)
        base_img = b["img"]
        probs_acc = None
        pred_acc = None
        std_acc = None
        for hflip, ang, sc in views:
            img_v = torch.flip(base_img, dims=[3]) if hflip else base_img
            img_v = _rotate_batch_tensor(img_v, ang, sc)
            with torch.autocast(device_type=dev.type, enabled=amp and dev.type == "cuda"):
                o = model(img_v, b["male"], b["chron"], b["chron_mask"])
            if "probs" in o and o["probs"] is not None:
                pv = o["probs"].detach().float()
                probs_acc = pv if probs_acc is None else (probs_acc + pv)
                if bins_np is None:
                    bins_np = np.arange(1, pv.shape[1] + 1, dtype=np.float64)
            else:
                pr = o["pred"].detach().float()
                sd = o["std"].detach().float()
                pred_acc = pr if pred_acc is None else (pred_acc + pr)
                std_acc = sd if std_acc is None else (std_acc + sd)

        nv = float(len(views))
        probs_batch = None
        if probs_acc is not None:
            probs_batch = (probs_acc / nv).cpu().numpy().astype(np.float32)
            mean_vals = (probs_batch.astype(np.float64) * bins_np[None, :]).sum(axis=1)
            var_vals = (probs_batch.astype(np.float64) * (bins_np[None, :] - mean_vals[:, None]) ** 2).sum(axis=1)
            std_vals = np.sqrt(np.clip(var_vals, 1e-8, None))
            if return_probs:
                prob_chunks.append(probs_batch)
        else:
            mean_vals = (pred_acc / nv).cpu().numpy().astype(np.float64)
            std_vals = (std_acc / nv).cpu().numpy().astype(np.float64)

        for i in range(len(b["id"])):
            pred_val = float(mean_vals[i])
            true_val = float(b["age"][i])
            std_val = float(std_vals[i])
            chron_val = float(b["chron"][i]) if float(b["chron_mask"][i]) > 0 else np.nan
            rows.append({
                "id": b["id"][i],
                "true": true_val,
                "pred": pred_val,
                "abs_error": abs(pred_val - true_val),
                "signed_error": pred_val - true_val,
                "std": std_val,
                "variance": std_val ** 2,
                "male": int(b["male"][i]),
                "chron_months": chron_val,
            })
    df = pd.DataFrame(rows)
    if not return_probs:
        return df
    probs = np.concatenate(prob_chunks, axis=0) if (prob_chunks and sum(len(x) for x in prob_chunks) == len(df)) else None
    return df, probs
