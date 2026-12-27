"""Leakage-free post-hoc validation calibration (temperature scaling, per-sex bias) and ensemble optimizer.

Strictly fits ALL parameters (T, per-sex affine bias, simplex ensemble weights) on `--val_dir` / `--val_preds`,
then applies those frozen parameters to `--test_preds` (if provided). Never optimizes on test labels.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from osga import metrics


def _load_probs_npz(path: Path) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    if not path.is_file():
        return None, None
    d = np.load(path, allow_pickle=True)
    return d["id"].astype(str), d["probs"].astype(np.float64)


def apply_temp_scaling(probs: np.ndarray, T: float) -> np.ndarray:
    eps = 1e-12
    logp = np.log(np.clip(probs, eps, 1.0)) / max(0.05, float(T))
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / np.clip(p.sum(axis=1, keepdims=True), eps, None)


def fit_temperature_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 minimizing discrete-bin NLL on validation set."""
    bins_idx = np.clip(np.rint(y_true).astype(int) - 1, 0, probs.shape[1] - 1)
    rows = np.arange(len(y_true))

    def nll(T: float) -> float:
        p = apply_temp_scaling(probs, T)
        return float(-np.log(np.clip(p[rows, bins_idx], 1e-12, 1.0)).mean())

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x)


def fit_per_sex_bias(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Fit validation-only additive shift per sex minimizing MAE (median residual)."""
    out = {}
    for sex_lbl, val in (("female", 0), ("male", 1)):
        sub = df[df["male"].astype(int) == val]
        if len(sub) >= 10:
            shift = float(np.median(sub["true"].to_numpy(float) - sub["pred"].to_numpy(float)))
        else:
            shift = 0.0
        out[sex_lbl] = {"bias_shift_months": round(shift, 4)}
    return out


def apply_per_sex_bias(df: pd.DataFrame, bias_map: dict[str, dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    is_male = out["male"].astype(int) == 1
    out["pred"] = np.where(
        is_male,
        out["pred"] + bias_map["male"]["bias_shift_months"],
        out["pred"] + bias_map["female"]["bias_shift_months"],
    )
    out["abs_error"] = (out["pred"] - out["true"]).abs()
    out["signed_error"] = out["pred"] - out["true"]
    return out


def optimize_ensemble_weights(val_preds: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Find non-negative simplex weights minimizing validation MAE (never uses test labels)."""
    M = np.stack(val_preds, axis=0)  # (K, N)
    k = M.shape[0]
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    def obj(w):
        w = np.clip(w, 0.0, 1.0)
        w = w / max(1e-12, w.sum())
        pred = (w[:, None] * M).sum(axis=0)
        return float(np.mean(np.abs(pred - y_val)))

    x0 = np.full(k, 1.0 / k, dtype=np.float64)
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bnds = [(0.0, 1.0)] * k
    res = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons)
    w = np.clip(res.x if res.success else x0, 0.0, 1.0)
    return w / max(1e-12, w.sum())


def _probs_to_stats(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bins = np.arange(1, probs.shape[1] + 1, dtype=np.float64)
    mean = (probs * bins[None, :]).sum(axis=1)
    var = (probs * (bins[None, :] - mean[:, None]) ** 2).sum(axis=1)
    return mean, np.sqrt(np.clip(var, 1e-8, None))


def cmd_calibrate(args):
    run_dir = Path(args.run_dir)
    val_df = pd.read_csv(run_dir / "preds_val.csv")
    _, val_probs = _load_probs_npz(run_dir / "probs_val.npz")
    if val_probs is None:
        raise SystemExit(f"Missing probs_val.npz in {run_dir}")

    T = fit_temperature_nll(val_probs, val_df["true"].to_numpy(float))
    val_cal_probs = apply_temp_scaling(val_probs, T)
    val_mean, val_std = _probs_to_stats(val_cal_probs)
    val_cal_df = val_df.copy()
    val_cal_df["pred"] = val_mean
    val_cal_df["std"] = val_std
    val_cal_df["variance"] = val_std ** 2
    val_cal_df["abs_error"] = (val_cal_df["pred"] - val_cal_df["true"]).abs()
    val_cal_df["signed_error"] = val_cal_df["pred"] - val_cal_df["true"]

    sex_bias = fit_per_sex_bias(val_cal_df) if args.apply_sex_bias else None
    val_final_df = apply_per_sex_bias(val_cal_df, sex_bias) if sex_bias else val_cal_df

    report = {
        "run_dir": str(run_dir),
        "fit_split": "val",
        "temperature_T": round(T, 4),
        "per_sex_bias": sex_bias,
        "val_before": metrics.full_report(val_df, probs=val_probs),
        "val_after_temp": metrics.full_report(val_cal_df, probs=val_cal_probs),
        "val_after_final": metrics.full_report(val_final_df, probs=val_cal_probs),
    }

    if (run_dir / "preds_test.csv").is_file() and (run_dir / "probs_test.npz").is_file():
        te_df = pd.read_csv(run_dir / "preds_test.csv")
        _, te_probs = _load_probs_npz(run_dir / "probs_test.npz")
        te_cal_probs = apply_temp_scaling(te_probs, T)
        te_mean, te_std = _probs_to_stats(te_cal_probs)
        te_cal_df = te_df.copy()
        te_cal_df["pred"] = te_mean
        te_cal_df["std"] = te_std
        te_cal_df["variance"] = te_std ** 2
        te_cal_df["abs_error"] = (te_cal_df["pred"] - te_cal_df["true"]).abs()
        te_cal_df["signed_error"] = te_cal_df["pred"] - te_cal_df["true"]
        te_final_df = apply_per_sex_bias(te_cal_df, sex_bias) if sex_bias else te_cal_df
        report["test_before"] = metrics.full_report(te_df, probs=te_probs)
        report["test_after_temp"] = metrics.full_report(te_cal_df, probs=te_cal_probs)
        report["test_after_final"] = metrics.full_report(te_final_df, probs=te_cal_probs)
        te_final_df.to_csv(run_dir / "preds_test_calibrated.csv", index=False)

    out_path = Path(args.out) if args.out else (run_dir / "posthoc_calibration.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "temperature_T": report["temperature_T"],
        "val_mae_before": round(report["val_before"]["overall"]["mae"], 4),
        "val_mae_after": round(report["val_after_final"]["overall"]["mae"], 4),
        "val_mce_before": report["val_before"]["interval_calibration"]["mean_calibration_error"],
        "val_mce_after": report["val_after_temp"]["interval_calibration"]["mean_calibration_error"],
        "test_mae_before": round(report["test_before"]["overall"]["mae"], 4) if "test_before" in report else None,
        "test_mae_after": round(report["test_after_final"]["overall"]["mae"], 4) if "test_after_final" in report else None,
        "test_mce_before": report["test_before"]["interval_calibration"]["mean_calibration_error"] if "test_before" in report else None,
        "test_mce_after": report["test_after_temp"]["interval_calibration"]["mean_calibration_error"] if "test_after_temp" in report else None,
        "saved": str(out_path),
    }, indent=2))


def cmd_ensemble(args):
    dirs = [Path(d) for d in args.runs]
    val_dfs = [pd.read_csv(d / "preds_val.csv").sort_values("id").reset_index(drop=True) for d in dirs]
    y_val = val_dfs[0]["true"].to_numpy(float)
    for df in val_dfs[1:]:
        assert (df["id"].astype(str) == val_dfs[0]["id"].astype(str)).all(), "Validation ID mismatch across runs"

    w = optimize_ensemble_weights([df["pred"].to_numpy(float) for df in val_dfs], y_val)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = {
        "members": [str(d) for d in dirs],
        "weights_fit_split": "val",
        "weights": [round(float(x), 4) for x in w],
    }

    for split in ("val", "test"):
        if not all((d / f"preds_{split}.csv").is_file() for d in dirs):
            continue
        dfs = [pd.read_csv(d / f"preds_{split}.csv").sort_values("id").reset_index(drop=True) for d in dirs]
        ens_df = dfs[0].copy()
        ens_pred = sum(w[i] * dfs[i]["pred"].to_numpy(float) for i in range(len(dirs)))
        prob_list = [_load_probs_npz(d / f"probs_{split}.npz") for d in dirs]
        ens_probs = None
        if all(p[1] is not None for p in prob_list):
            # Align by ID order
            aligned = []
            ref_ids = dfs[0]["id"].astype(str).to_numpy()
            for ids_i, pr_i in prob_list:
                idx_map = {str(s): j for j, s in enumerate(ids_i)}
                aligned.append(pr_i[[idx_map[s] for s in ref_ids]])
            ens_probs = sum(w[i] * aligned[i] for i in range(len(dirs)))
            ens_pred, ens_std = _probs_to_stats(ens_probs)
            ens_df["std"] = ens_std
            ens_df["variance"] = ens_std ** 2
            np.savez_compressed(out_dir / f"probs_{split}.npz", id=ref_ids, probs=ens_probs.astype(np.float16))
        else:
            pmat = np.stack([d["pred"].to_numpy(float) for d in dfs], axis=0)
            ens_df["std"] = pmat.std(axis=0)
            ens_df["variance"] = ens_df["std"] ** 2
        ens_df["pred"] = ens_pred
        ens_df["abs_error"] = (ens_df["pred"] - ens_df["true"]).abs()
        ens_df["signed_error"] = ens_df["pred"] - ens_df["true"]
        ens_df.to_csv(out_dir / f"preds_{split}.csv", index=False)
        res[f"metrics_{split}"] = metrics.full_report(ens_df, probs=ens_probs)

    (out_dir / "ensemble_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({
        "weights": dict(zip([d.name for d in dirs], res["weights"])),
        "val_mae": round(res["metrics_val"]["overall"]["mae"], 4) if "metrics_val" in res else None,
        "test_mae": round(res["metrics_test"]["overall"]["mae"], 4) if "metrics_test" in res else None,
        "saved": str(out_dir / "ensemble_summary.json"),
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("calibrate")
    pc.add_argument("--run_dir", required=True)
    pc.add_argument("--apply_sex_bias", action="store_true")
    pc.add_argument("--out", default=None)
    pe = sub.add_parser("ensemble")
    pe.add_argument("--runs", nargs="+", required=True)
    pe.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    if args.cmd == "calibrate":
        cmd_calibrate(args)
    else:
        cmd_ensemble(args)


if __name__ == "__main__":
    main()
