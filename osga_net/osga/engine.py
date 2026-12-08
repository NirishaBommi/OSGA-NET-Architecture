"""Shared train/eval loop helpers."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch


def to_device(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def forward(model, b):
    return model(b["img"], b["male"], b["chron"], b["chron_mask"])


@torch.no_grad()
def predict_loader(model, loader, dev, amp=False, return_probs: bool = False):
    model.eval()
    rows = []
    prob_chunks = []
    for b in loader:
        b = to_device(b, dev)
        with torch.autocast(device_type=dev.type, enabled=amp and dev.type == "cuda"):
            o = forward(model, b)
        probs_batch = o["probs"].detach().cpu().numpy().astype(np.float32) if ("probs" in o and o["probs"] is not None) else None
        if return_probs and probs_batch is not None:
            prob_chunks.append(probs_batch)
        for i in range(len(b["id"])):
            pred_val = float(o["pred"][i])
            true_val = float(b["age"][i])
            std_val = float(o["std"][i])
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
