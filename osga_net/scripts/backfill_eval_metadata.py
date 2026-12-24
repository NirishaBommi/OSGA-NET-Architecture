"""Refresh evaluation metrics (R2, min_ae, max_ae) from saved predictions and benchmark real params & latency.

Does NOT retrain or alter any checkpoint weights. Reads existing runs/*/preds_*.csv + best.pt.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from osga import metrics
from osga.dataset import BoneAgeDataset
from osga.model import build_model
import collect_results
import export_paper_results

ENSEMBLE_CANDS = ["runs/osga_original/best.pt", "runs/ablation_osga_full/best.pt", "runs/base_effnet_concat/best.pt"]


def benchmark_checkpoint(ckpt_path: Path, sample_df: pd.DataFrame, dev: torch.device) -> dict:
    ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    mkw = dict(ck.get("model_kwargs", {}))
    mkw["pretrained"] = False
    model = build_model(ck["model_name"], **mkw).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    ds = BoneAgeDataset(sample_df, img_size=ck.get("img_size", 384), train=False, landmark_source="none")
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    batches = []
    for b in dl:
        batches.append((
            b["img"].to(dev),
            b["male"].to(dev),
            b["chron"].to(dev),
            b["chron_mask"].to(dev),
        ))
    if not batches:
        return {"total_params": total_params, "trainable_params": trainable_params, "inference_ms_per_image": None}

    with torch.no_grad():
        # Warmup on first batch
        img0, m0, c0, cm0 = batches[0]
        _ = model(img0, m0, c0, cm0)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_imgs = 0
        for img, m, c, cm in batches:
            _ = model(img, m, c, cm)
            n_imgs += int(img.shape[0])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "inference_ms_per_image": round((elapsed * 1000.0) / max(1, n_imgs), 3),
    }


def main():
    runs_dir = ROOT / "runs"
    splits_df = pd.read_csv(ROOT / "data" / "splits.csv")
    bench_df = splits_df[splits_df["split"] == "test"].head(32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Backfilling metrics & benchmarking on device={dev} with {len(bench_df)} samples...")

    bench_cache: dict[str, dict] = {}
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        ckpt = run_dir / "best.pt"
        if ckpt.is_file():
            try:
                bench_cache[run_dir.name] = benchmark_checkpoint(ckpt, bench_df, dev)
                print(f"  benchmarked {run_dir.name}: {bench_cache[run_dir.name]}")
            except Exception as exc:
                print(f"  skip benchmark {run_dir.name}: {exc}")

    # Refresh metrics_val.json and metrics_test.json from real preds_*.csv
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        binfo = bench_cache.get(run_dir.name)
        for split in ("val", "test"):
            mp = run_dir / f"metrics_{split}.json"
            pp = run_dir / f"preds_{split}.csv"
            if not pp.is_file():
                continue
            existing = json.loads(mp.read_text()) if mp.is_file() else {}
            pred_df = pd.read_csv(pp)
            probs = None
            zp = run_dir / f"probs_{split}.npz"
            if zp.is_file():
                with np.load(zp) as z:
                    probs = z["probs"].astype(np.float32) if "probs" in z else None
            rep = metrics.full_report(pred_df, probs=probs)
            rep["split"] = split
            rep["split_protocol"] = existing.get("split_protocol", "development split - not comparable to Table II")
            if "checkpoint" in existing:
                rep["checkpoint"] = existing["checkpoint"]
            if "ensemble_members" in existing:
                rep["ensemble_members"] = existing["ensemble_members"]
                members = existing["ensemble_members"]
                m_keys = [Path(m).parent.name for m in members]
                m_infos = [bench_cache[k] for k in m_keys if k in bench_cache]
                if len(m_infos) == len(members):
                    rep["total_params"] = int(sum(x["total_params"] for x in m_infos))
                    rep["trainable_params"] = int(sum(x["trainable_params"] for x in m_infos))
                    rep["inference_ms_per_image"] = round(float(sum(x["inference_ms_per_image"] for x in m_infos if x["inference_ms_per_image"] is not None)), 3)
            elif binfo:
                rep.update(binfo)
            metrics.save_json(rep, mp)

    for split in ("val", "test"):
        res = collect_results.collect(str(runs_dir), split)
        json.dump(res, open(ROOT / "results" / "results.json", "w"), indent=2)
        (ROOT / "results" / "tables.md").write_text(collect_results.markdown(res), encoding="utf-8")

    export_paper_results.export_all("ablation_osga_full", "test", runs_root=runs_dir, results_root=ROOT / "results", ckpts_root=ROOT / "checkpoints", splits_csv=ROOT / "data" / "splits.csv")
    print("Backfill & IEEE export completed successfully.")


if __name__ == "__main__":
    main()
