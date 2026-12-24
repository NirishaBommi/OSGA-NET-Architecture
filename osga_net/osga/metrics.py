from __future__ import annotations
import json
import numpy as np
import pandas as pd

COVERAGE_LEVELS = (0.50, 0.80, 0.90, 0.95)


def basic(y, p):
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    err = p_arr - y_arr
    ae = np.abs(err)
    if len(ae) == 0:
        return {"n": 0}
    pearson_r = None
    if len(y_arr) >= 2 and float(np.std(y_arr)) > 0 and float(np.std(p_arr)) > 0:
        pearson_r = float(np.corrcoef(y_arr, p_arr)[0, 1])
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    return {
        "n": int(len(ae)),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": r2,
        "acc_6mo": float((ae <= 6).mean() * 100),
        "acc_12mo": float((ae <= 12).mean() * 100),
        "pearson_r": pearson_r,
        "mean_error": float(err.mean()),
        "median_ae": float(np.median(ae)),
        "min_ae": float(ae.min()),
        "max_ae": float(ae.max()),
        "error_sd": float(ae.std()),
        "signed_error_sd": float(err.std()),
    }


def stratified(df: pd.DataFrame):
    """df columns: true, pred, male. Bands follow the paper: female <=11y vs >11y, male <=13y vs >13y."""
    out = {}
    is_male = df.male.astype(int) == 1
    is_fem = df.male.astype(int) == 0
    for name, m in (("female", is_fem), ("male", is_male)):
        out[name] = basic(df.true[m], df.pred[m])
    cut = np.where(is_male, 156.0, 132.0)
    out["younger_band"] = basic(df.true[df.true <= cut], df.pred[df.true <= cut])
    out["older_band"] = basic(df.true[df.true > cut], df.pred[df.true > cut])
    out["younger_female"] = basic(df.true[is_fem & (df.true <= 132.0)], df.pred[is_fem & (df.true <= 132.0)])
    out["older_female"] = basic(df.true[is_fem & (df.true > 132.0)], df.pred[is_fem & (df.true > 132.0)])
    out["younger_male"] = basic(df.true[is_male & (df.true <= 156.0)], df.pred[is_male & (df.true <= 156.0)])
    out["older_male"] = basic(df.true[is_male & (df.true > 156.0)], df.pred[is_male & (df.true > 156.0)])
    return out


def central_intervals_from_probs(probs: np.ndarray, levels=COVERAGE_LEVELS) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Compute central [alpha/2, 1-alpha/2] prediction intervals in months (1..K) from ordinal distributions."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    cdf = np.cumsum(p, axis=1)
    bins = np.arange(1, p.shape[1] + 1, dtype=np.float64)
    out: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for lvl in levels:
        q_lo = (1.0 - lvl) / 2.0
        q_hi = 1.0 - q_lo
        lo = np.empty(p.shape[0], dtype=np.float64)
        hi = np.empty(p.shape[0], dtype=np.float64)
        for i in range(p.shape[0]):
            lo[i] = bins[min(int(np.searchsorted(cdf[i], q_lo, side="left")), len(bins) - 1)]
            hi[i] = bins[min(int(np.searchsorted(cdf[i], q_hi, side="left")), len(bins) - 1)]
        out[float(lvl)] = (lo, hi)
    return out


def interval_calibration(df: pd.DataFrame, probs: np.ndarray | None = None, levels=COVERAGE_LEVELS) -> dict:
    """Evaluate empirical central prediction interval coverage against nominal levels."""
    y = df["true"].to_numpy(dtype=np.float64)
    s = df["std"].to_numpy(dtype=np.float64) if "std" in df.columns else np.zeros_like(y)
    has_probs = probs is not None and len(probs) == len(df)
    has_saved_cols = all(f"pi{int(round(lvl * 100))}_lo" in df.columns and f"pi{int(round(lvl * 100))}_hi" in df.columns for lvl in levels)
    if len(y) == 0 or ((not has_probs) and (not has_saved_cols) and (np.allclose(s, 0) or np.std(s) == 0)):
        return {
            "available": False,
            "method": None,
            "mean_calibration_error": None,
            "is_calibrated": None,
            "levels": [],
            "note": "Ordinal probability distribution / uncertainty std unavailable for this model.",
        }

    intervals: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    method = "ordinal_pmf_quantiles"
    if has_probs:
        intervals = central_intervals_from_probs(probs, levels=levels)
    elif has_saved_cols:
        for lvl in levels:
            tag = int(round(lvl * 100))
            intervals[float(lvl)] = (df[f"pi{tag}_lo"].to_numpy(dtype=np.float64), df[f"pi{tag}_hi"].to_numpy(dtype=np.float64))
    else:
        return {
            "available": False,
            "method": None,
            "mean_calibration_error": None,
            "is_calibrated": None,
            "levels": [],
            "note": "Raw ordinal PMFs not present; run evaluate.py to compute empirical central intervals.",
        }

    rows = []
    errors = []
    for lvl in levels:
        lo, hi = intervals[float(lvl)]
        covered = (y >= lo) & (y <= hi)
        obs = float(covered.mean())
        cal_err = abs(obs - float(lvl))
        errors.append(cal_err)
        rows.append({
            "expected_coverage": float(lvl),
            "expected_pct": round(float(lvl) * 100.0, 1),
            "observed_coverage": round(obs, 4),
            "observed_pct": round(obs * 100.0, 2),
            "calibration_error": round(cal_err, 4),
            "signed_coverage_gap": round(obs - float(lvl), 4),
            "mean_interval_width_months": round(float((hi - lo).mean()), 2),
        })

    mce = float(np.mean(errors)) if errors else None
    is_cal = bool(mce is not None and mce <= 0.05)
    note = (
        f"Empirical central PMF coverage measured across {', '.join(f'{int(l*100)}%' for l in levels)} "
        f"(mean abs calibration error = {mce:.3f}). "
        + ("Observed coverage tracks nominal levels within ±5%." if is_cal else "Intervals show miscalibration (>5% mean gap); uncertainty should not be treated as strictly calibrated without post-hoc validation scaling.")
    )
    return {
        "available": True,
        "method": method,
        "mean_calibration_error": round(mce, 4) if mce is not None else None,
        "is_calibrated": is_cal,
        "levels": rows,
        "note": note,
    }


def calibration(df: pd.DataFrame, bins=5):
    """Pearson r between predicted std/var and |error| + a reliability table (needs df.std > 0)."""
    ae = np.abs(df.true - df.pred).to_numpy()
    s = df["std"].to_numpy()
    if len(ae) < 5 or np.allclose(s, 0) or np.std(s) == 0:
        return {"pearson_std_vs_abs_err": None, "pearson_var_vs_abs_err": None, "reliability": []}
    r_std = float(np.corrcoef(s, ae)[0, 1])
    v = s ** 2
    r_var = float(np.corrcoef(v, ae)[0, 1]) if float(np.std(v)) > 0 else None
    q = pd.qcut(pd.Series(s), min(bins, len(s)), duplicates="drop", labels=False)
    rel = [
        {
            "bin": int(b),
            "mean_std": float(s[q == b].mean()),
            "mean_var": float(v[q == b].mean()),
            "mean_abs_err": float(ae[q == b].mean()),
            "n": int((q == b).sum()),
        }
        for b in sorted(q.unique())
    ]
    return {"pearson_std_vs_abs_err": r_std, "pearson_var_vs_abs_err": r_var, "reliability": rel}


def bootstrap_ci(values, n=1000, seed=0, alpha=0.05):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(ae_a, ae_b, n=1000, seed=0, return_distribution=False):
    """Difference in MAE (a - b) on the SAME cases; negative favours model a."""
    d = np.asarray(ae_a, float) - np.asarray(ae_b, float)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    lo, hi = np.quantile(means, [0.025, 0.975])
    res = {
        "n_samples": int(len(d)),
        "resamples": int(n),
        "mean_diff": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "significant": bool(lo > 0 or hi < 0),
    }
    if return_distribution:
        res["bootstrap_means"] = means.round(4).tolist()
    return res


def full_report(df: pd.DataFrame, probs: np.ndarray | None = None):
    rep = {
        "overall": basic(df.true, df.pred),
        "stratified": stratified(df),
        "calibration": calibration(df),
        "interval_calibration": interval_calibration(df, probs=probs),
    }
    if len(df) > 0:
        _, lo, hi = bootstrap_ci(np.abs(df.true - df.pred))
        rep["overall"].update(mae_ci95=[lo, hi])
    return rep


def summarize_film_tensors(g: np.ndarray, b: np.ndarray, pre_n: np.ndarray | None = None, post_n: np.ndarray | None = None) -> dict:
    """Summarize [K, D] FiLM gamma/beta arrays into scalar stats and per-node distributions."""
    return {
        "gamma_summary": {
            "min": round(float(g.min()), 4),
            "max": round(float(g.max()), 4),
            "mean": round(float(g.mean()), 4),
            "std": round(float(g.std()), 4),
        },
        "beta_summary": {
            "min": round(float(b.min()), 4),
            "max": round(float(b.max()), 4),
            "mean": round(float(b.mean()), 4),
            "std": round(float(b.std()), 4),
        },
        "gamma_node_mean": [round(float(v), 5) for v in g.mean(axis=-1)],
        "gamma_node_l2": [round(float(v), 4) for v in np.linalg.norm(g, axis=-1)],
        "beta_node_mean": [round(float(v), 5) for v in b.mean(axis=-1)],
        "beta_node_l2": [round(float(v), 4) for v in np.linalg.norm(b, axis=-1)],
        "pre_film_norm": [round(float(v), 4) for v in pre_n] if pre_n is not None else None,
        "post_film_norm": [round(float(v), 4) for v in post_n] if post_n is not None else None,
    }


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
