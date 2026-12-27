"""Evaluate a trained checkpoint (or an ensemble of checkpoints) on a split and write predictions + metrics.
  python evaluate.py --ckpt runs/osga/best.pt --splits data/splits.csv --split test
  python evaluate.py --ensemble runs/a/best.pt runs/b/best.pt --out_dir runs/base_ensemble --splits data/splits.csv --split test
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from osga.dataset import BoneAgeDataset
from osga.model import build_model
from osga.engine import predict_loader
from osga import metrics


def detect_split_protocol(splits_df: pd.DataFrame) -> str:
    n_tr = int((splits_df.split == "train").sum())
    n_va = int((splits_df.split == "val").sum())
    n_te = int((splits_df.split == "test").sum())
    if n_tr == 12611 and n_va == 1425 and n_te == 200:
        return "official RSNA split (Table II)"
    return "development split - not comparable to Table II"


def eval_single_ckpt(ckpt_path: str, df: pd.DataFrame, batch_size: int, workers: int, dev: torch.device,
                     return_meta: bool = False, tta: str = "none", roi_csv: str | None = None, amp: bool = False):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mkw = dict(ck.get("model_kwargs", {}))
    mkw["pretrained"] = False
    model = build_model(ck["model_name"], **mkw).to(dev)
    model.load_state_dict(ck["model"])
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    pp = dict(ck.get("preprocess_cfg") or {})
    ds_kw = dict(
        img_size=ck["img_size"],
        train=False,
        landmark_source="none",
        normalize_orientation=bool(pp.get("normalize_orientation", False)),
        trim_border=bool(pp.get("trim_border", False)),
        landmark_scheme=str(pp.get("landmark_scheme", getattr(model, "landmark_scheme", "legacy13"))),
        roi_csv=roi_csv or pp.get("roi_csv"),
        use_escobar_crop=bool(pp.get("use_escobar_crop", False)),
        use_upright_align=bool(pp.get("use_upright_align", False)),
        contrast_mode=str(pp.get("contrast_mode", "clahe")),
    )
    dl = DataLoader(BoneAgeDataset(df, **ds_kw), batch_size, num_workers=workers)
    t0 = time.perf_counter()
    pred, probs = predict_loader(model, dl, dev, amp=amp, return_probs=True, tta=tta)
    eval_sec = float(time.perf_counter() - t0)
    if not return_meta:
        return pred, probs
    return pred, probs, {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "eval_duration_sec": round(eval_sec, 3),
        "inference_ms_per_image": round((eval_sec * 1000.0) / max(1, len(pred)), 3),
        "landmark_scheme": getattr(model, "landmark_scheme", "legacy13"),
        "tta": tta,
        "preprocess_cfg": pp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="checkpoint path to evaluate")
    ap.add_argument("--ensemble", nargs="+", help="optional list of checkpoints to average predictions/PMFs")
    ap.add_argument("--out_dir", help="output directory when using --ensemble")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--tta", default="none", choices=["none", "flip", "full"], help="deterministic test-time augmentation")
    ap.add_argument("--roi_csv", default=None, help="override ROI CSV path from checkpoint preprocess_cfg")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out_suffix", default="", help="optional suffix for preds/metrics filenames (e.g. _tta)")
    a = ap.parse_args()

    if not a.ckpt and not a.ensemble:
        raise SystemExit("Specify either --ckpt or --ensemble")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_df = pd.read_csv(a.splits)
    split_protocol = detect_split_protocol(full_df)
    df = full_df[(full_df.split == "train") & (full_df.fold == a.fold)] if a.fold >= 0 else full_df[full_df.split == a.split]
    if a.max_samples:
        df = df.head(a.max_samples)
    if df.empty:
        raise SystemExit(f"no rows for split={a.split}")

    if a.ensemble:
        out = os.path.abspath(a.out_dir or "runs/base_ensemble")
        os.makedirs(out, exist_ok=True)
        member_dfs, member_probs, member_metas = [], [], []
        for cp in a.ensemble:
            mdf, mp, mm = eval_single_ckpt(cp, df, a.batch_size, a.workers, dev, return_meta=True,
                                           tta=a.tta, roi_csv=a.roi_csv, amp=a.amp)
            member_dfs.append(mdf)
            member_metas.append(mm)
            if mp is not None:
                member_probs.append(mp)
        eval_meta = {
            "total_params": int(sum(m["total_params"] for m in member_metas)),
            "trainable_params": int(sum(m["trainable_params"] for m in member_metas)),
            "eval_duration_sec": round(float(sum(m["eval_duration_sec"] for m in member_metas)), 3),
            "inference_ms_per_image": round(float(sum(m["inference_ms_per_image"] for m in member_metas)), 3),
            "landmark_scheme": member_metas[0].get("landmark_scheme", "legacy13") if member_metas else "legacy13",
        }
        pred = member_dfs[0].copy()
        preds_mat = np.stack([d["pred"].to_numpy(float) for d in member_dfs], axis=0)
        pred["pred"] = preds_mat.mean(axis=0)
        if len(member_probs) == len(member_dfs):
            probs = np.mean(np.stack(member_probs, axis=0), axis=0)
            bins = np.arange(1, probs.shape[1] + 1, dtype=float)
            mean = (probs * bins).sum(axis=1)
            var = (probs * (bins[None, :] - mean[:, None]) ** 2).sum(axis=1)
            pred["pred"] = mean
            pred["std"] = np.sqrt(np.clip(var, 1e-8, None))
        else:
            probs = None
            pred["std"] = preds_mat.std(axis=0)
        pred["abs_error"] = (pred["pred"] - pred["true"]).abs()
        pred["signed_error"] = pred["pred"] - pred["true"]
        pred["variance"] = pred["std"] ** 2
    else:
        out = os.path.dirname(os.path.abspath(a.ckpt))
        pred, probs, eval_meta = eval_single_ckpt(a.ckpt, df, a.batch_size, a.workers, dev, return_meta=True,
                                                  tta=a.tta, roi_csv=a.roi_csv, amp=a.amp)

    tag = (f"fold{a.fold}" if a.fold >= 0 else a.split) + str(a.out_suffix or "")
    if probs is not None and len(probs) == len(pred):
        iv = metrics.central_intervals_from_probs(probs)
        for lvl, (lo, hi) in iv.items():
            ptag = int(round(lvl * 100))
            pred[f"pi{ptag}_lo"] = np.round(lo, 1)
            pred[f"pi{ptag}_hi"] = np.round(hi, 1)
        pred["dist_peak_month"] = (np.argmax(probs, axis=1) + 1).astype(int)
        pred["dist_peak_prob"] = np.round(np.max(probs, axis=1), 5)
        np.savez_compressed(os.path.join(out, f"probs_{tag}.npz"), id=pred["id"].to_numpy(), probs=probs.astype(np.float16))

    pred.to_csv(os.path.join(out, f"preds_{tag}.csv"), index=False)
    rep = metrics.full_report(pred, probs=probs)
    rep["split"] = a.split
    rep["split_protocol"] = split_protocol
    rep["checkpoint"] = os.path.basename(a.ckpt) if a.ckpt else "ensemble"
    rep.update(eval_meta)
    if a.ensemble:
        rep["ensemble_members"] = [os.path.relpath(p) for p in a.ensemble]
    metrics.save_json(rep, os.path.join(out, f"metrics_{tag}.json"))

    if rep["interval_calibration"].get("available"):
        pd.DataFrame(rep["interval_calibration"]["levels"]).to_csv(
            os.path.join(out, f"calibration_intervals_{tag}.csv"), index=False
        )

    if a.split == "val" and (pred["std"] > 0).any():
        cal_payload = {
            "uncertainty_threshold_p90": float(pred["std"].quantile(0.9)),
            "interval_calibration": rep["interval_calibration"],
            "split_protocol": split_protocol,
        }
        metrics.save_json(cal_payload, os.path.join(out, "calibration.json"))

    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
