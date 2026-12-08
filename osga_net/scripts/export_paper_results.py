"""Generate the complete OSGA-Net paper tables, visualizations, PDF report, and Phase 6 export tree from REAL runs.

  python scripts/export_paper_results.py --run ablation_osga_full --split test
"""
from __future__ import annotations
import argparse, json, os, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak
from reportlab.lib.styles import getSampleStyleSheet

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from osga import metrics
from osga.predictor import BoneAgePredictor
from collect_results import collect, BASELINES, TABLE_V, markdown as collect_markdown
from xlsx_export import save_xlsx
import paper_figures as pf

PAPER_SPLIT_REF = {"train": (12611, 6833, 5778), "val": (1425, 773, 652), "test": (200, 100, 100)}
LITERATURE_TABLE = [
    {"method": "BoNet (deformation CNN)", "year": 2017, "mae": 9.60, "ref": "Spampinato et al. [18]"},
    {"method": "ResNet-50", "year": 2018, "mae": 6.24, "ref": "Larson et al. [17]"},
    {"method": "Two-stage deep network", "year": 2018, "mae": 5.98, "ref": "Chu et al. [10]"},
    {"method": "16Bit Inception-V3 (RSNA winner)", "year": 2018, "mae": 4.27, "ref": "Halabi et al. [16] (MAD)"},
    {"method": "RSNA 4-model ensemble", "year": 2019, "mae": 3.79, "ref": "Pan et al. [15] (MAD)"},
    {"method": "Cascaded critical-region CNN", "year": 2023, "mae": 5.45, "ref": "Liu et al. [6]"},
    {"method": "Two-stage YOLOv5 + Swin Transformer", "year": 2023, "mae": 4.59, "ref": "Mao et al. [3]"},
    {"method": "Concatenation EfficientNetV2-S", "year": 2024, "mae": 4.92, "ref": "Kim et al. [1] (0.410 yr)"},
    {"method": "Two-stream global-local fusion", "year": 2025, "mae": 3.81, "ref": "Lou et al. [22]"},
]


def _write_table_formats(name: str, rows: list[dict], dirs: list[Path]):
    df = pd.DataFrame(rows)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / f"{name}.csv", index=False)
        (d / f"{name}.json").write_text(json.dumps(rows, indent=2))


def _load_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def export_all(run_id: str, split: str = "test", runs_root: Path = ROOT / "runs",
               results_root: Path = ROOT / "results", ckpts_root: Path = ROOT / "checkpoints",
               splits_csv: Path = ROOT / "data" / "splits.csv") -> dict:
    run_dir = runs_root / run_id
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")

    # Directory setup
    stage1_dir = results_root / "stage1"
    stage2_dir = results_root / "stage2"
    eval_dir = results_root / "evaluation"
    vis_dir = results_root / "visualizations"
    ptab_dir = results_root / "paper_tables"
    paper_tab_dir = results_root / "paper" / "tables"
    paper_fig_dir = results_root / "paper" / "figures"
    paper_rep_dir = results_root / "paper" / "reports"
    for d in (
        ckpts_root, stage1_dir / "landmark_predictions", stage1_dir / "heatmaps",
        stage2_dir, eval_dir, vis_dir / "training_curves", vis_dir / "landmark_overlays",
        vis_dir / "landmark_heatmaps", vis_dir / "graph_attention", vis_dir / "prediction_plots",
        vis_dir / "calibration_plots", ptab_dir, paper_tab_dir, paper_fig_dir, paper_rep_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    pending_items: list[str] = []
    complete_items: list[str] = []

    # 1. Checkpoints export (.pth copies matching spec without breaking .pt originals)
    for src_name, dst_name in (("stage1_best.pt", "stage1_best.pth"), ("best.pt", "stage2_best.pth"), ("last.pt", "stage2_last.pth")):
        sp = run_dir / src_name
        if sp.is_file():
            shutil.copy2(sp, ckpts_root / dst_name)
            complete_items.append(f"checkpoints/{dst_name}")
        else:
            pending_items.append(f"checkpoints/{dst_name} (not present separately in {run_id}; train with --stage 1 / train.py)")

    # 2. Load splits & verify manifest counts
    splits_df = pd.read_csv(splits_csv) if splits_csv.is_file() else pd.DataFrame()
    n_tr = int((splits_df.split == "train").sum()) if not splits_df.empty else 0
    n_va = int((splits_df.split == "val").sum()) if not splits_df.empty else 0
    n_te = int((splits_df.split == "test").sum()) if not splits_df.empty else 0
    is_official = (n_tr, n_va, n_te) == (12611, 1425, 200)
    split_protocol = "official RSNA split (Table II)" if is_official else "development split - not comparable to Table II"

    # Table 1: Dataset distribution
    t1_rows = []
    for sp_name, ref_vals in (("train", PAPER_SPLIT_REF["train"]), ("val", PAPER_SPLIT_REF["val"]), ("test", PAPER_SPLIT_REF["test"])):
        sub = splits_df[splits_df.split == sp_name] if not splits_df.empty else pd.DataFrame()
        tot = int(len(sub))
        mc = int(sub["male"].astype(int).sum()) if tot else 0
        fc = tot - mc
        t1_rows.append({
            "Split": sp_name.capitalize(),
            "Active Manifest Total": tot,
            "Active Male": f"{mc} ({100*mc/max(1,tot):.1f}%)" if tot else "0",
            "Active Female": f"{fc} ({100*fc/max(1,tot):.1f}%)" if tot else "0",
            "Official Table II Total": ref_vals[0],
            "Official Male": ref_vals[1],
            "Official Female": ref_vals[2],
            "Protocol": split_protocol,
        })
    t1_rows.append({
        "Split": "Total",
        "Active Manifest Total": n_tr + n_va + n_te,
        "Active Male": int(splits_df["male"].astype(int).sum()) if not splits_df.empty else 0,
        "Active Female": int((1 - splits_df["male"].astype(int)).sum()) if not splits_df.empty else 0,
        "Official Table II Total": 14236,
        "Official Male": 7706,
        "Official Female": 6530,
        "Protocol": split_protocol,
    })
    _write_table_formats("table1_dataset_distribution", t1_rows, [ptab_dir, paper_tab_dir])
    pd.DataFrame(t1_rows).to_csv(ptab_dir / "dataset_table.csv", index=False)

    # 3. Training config & history -> Stage 1 + Stage 2 CSVs + Table 2
    args = _load_json(run_dir / "args.json", {})
    cfg = _load_json(run_dir / "config.json", {})
    hist = _load_json(run_dir / "history.json", [])
    hist_df = pd.DataFrame(hist)
    s1_df = hist_df[hist_df["stage"] == 1] if not hist_df.empty and "stage" in hist_df.columns else pd.DataFrame()
    s2_df = hist_df[hist_df["stage"] == 2] if not hist_df.empty and "stage" in hist_df.columns else pd.DataFrame()

    if not s1_df.empty:
        s1_df.to_csv(stage1_dir / "stage1_training_history.csv", index=False)
        s1_df[["epoch", "train_loss"]].to_csv(stage1_dir / "train_loss.csv", index=False)
        val_cols = ["epoch"] + [c for c in ("val_heatmap_mse", "val_loss") if c in s1_df.columns]
        s1_df[val_cols].to_csv(stage1_dir / "validation_loss.csv", index=False)
        (stage1_dir / "stage1_metrics.json").write_text(json.dumps({
            "run_id": run_id, "epochs_completed": int(len(s1_df)),
            "val_mse_logged": bool("val_heatmap_mse" in s1_df.columns and s1_df["val_heatmap_mse"].notna().any()),
            "last_epoch": s1_df.iloc[-1].to_dict(),
        }, indent=2))
        complete_items.append("results/stage1/training_history")
    else:
        pending_items.append(f"results/stage1/training_history ({run_id} ran 0 Stage 1 epochs)")

    if not s2_df.empty:
        s2_df.to_csv(stage2_dir / "stage2_training_history.csv", index=False)
        s2_df[["epoch", "train_loss"]].to_csv(stage2_dir / "train_loss.csv", index=False)
        vcols = [c for c in ("epoch", "val_loss", "val_mae", "val_rmse", "sec") if c in s2_df.columns]
        s2_df[vcols].to_csv(stage2_dir / "validation_metrics.csv", index=False)
        best_val_mae = float(s2_df["val_mae"].min()) if "val_mae" in s2_df.columns else None
        (stage2_dir / "stage2_metrics.json").write_text(json.dumps({
            "run_id": run_id, "epochs_completed": int(len(s2_df)),
            "best_val_mae": best_val_mae, "split_protocol": split_protocol,
        }, indent=2))
        complete_items.append("results/stage2/training_history")

    img_size = int(cfg.get("img_size", args.get("img_size", 384)))
    bs_raw = int(cfg.get("batch_size", args.get("batch_size", 32)))
    acc_steps = int(cfg.get("accum_steps", args.get("accum_steps", 1)))
    t2_rows = [
        {"Parameter": "Backbone", "Actual Run Value": cfg.get("backbone", "EfficientNetV2-S"), "Paper Specification": "EfficientNetV2-S (ImageNet)"},
        {"Parameter": "Input / Feature / Heatmap Shapes", "Actual Run Value": f"3×{img_size}×{img_size} / 1280×{img_size//32}×{img_size//32} / 13×{img_size//8}×{img_size//8}", "Paper Specification": "1×384×384 / 1280×12×12 / 13×12×12"},
        {"Parameter": "Batch Size", "Actual Run Value": f"{bs_raw} × {acc_steps} accum (eff. {bs_raw*acc_steps})", "Paper Specification": "32"},
        {"Parameter": "Optimizer & LR Schedule", "Actual Run Value": f"AdamW (lr={args.get('lr')}, wd={args.get('weight_decay')}), Cosine", "Paper Specification": "Adam, Cosine"},
        {"Parameter": "Stage 1 Epochs (pretrain)", "Actual Run Value": f"{args.get('epochs1', 0)} (ran {len(s1_df)})", "Paper Specification": "Up to 20"},
        {"Parameter": "Stage 2 Epochs (joint)", "Actual Run Value": f"{args.get('epochs2', 0)} (ran {len(s2_df)})", "Paper Specification": "Up to 50"},
        {"Parameter": "GAT Architecture", "Actual Run Value": f"2 layers × 4 heads, 20 undirected edges (Pure PyTorch)", "Paper Specification": "2 layers × 4 heads, 18-24 edges (PyG)"},
        {"Parameter": "Ordinal Bins / Heatmap Weight λ", "Actual Run Value": f"228 bins (1–228 mo), λ={args.get('lam', 0.3)}", "Paper Specification": "228 bins, λ=0.3"},
        {"Parameter": "Landmark Prior & FiLM Metadata", "Actual Run Value": f"{args.get('landmark_source_effective', args.get('landmark_source', 'template'))} (Otsu bbox), Sex only (use_chron={args.get('use_chron', False)})", "Paper Specification": "Escobar prior, Sex + Chron Age"},
        {"Parameter": "Evaluation Split Tag", "Actual Run Value": split_protocol, "Paper Specification": "Official RSNA 12,611 / 1,425 / 200"},
    ]
    _write_table_formats("table2_training_configuration", t2_rows, [ptab_dir, paper_tab_dir])

    # 4. Main evaluation, predictions, subgroups, uncertainty
    eval_rep = _load_json(run_dir / f"metrics_{split}.json")
    preds_path = run_dir / f"preds_{split}.csv"
    preds_df = pd.read_csv(preds_path) if preds_path.is_file() else pd.DataFrame()
    if not preds_df.empty:
        preds_df.to_csv(stage2_dir / "predictions.csv", index=False)
        complete_items.append(f"results/stage2/predictions.csv ({len(preds_df)} rows)")
    else:
        pending_items.append(f"results/stage2/predictions.csv (missing {preds_path})")

    if eval_rep:
        (eval_dir / "test_metrics.json").write_text(json.dumps(eval_rep, indent=2))
        st = eval_rep.get("stratified", {})
        sub_order = [
            ("male", "Male"), ("female", "Female"),
            ("younger_female", "Younger female (≤11y)"), ("older_female", "Older female (>11y)"),
            ("younger_male", "Younger male (≤13y)"), ("older_male", "Older male (>13y)"),
        ]
        sg_rows = []
        for k, lbl in sub_order:
            d = st.get(k, {})
            if d and d.get("n", 0) > 0:
                sg_rows.append({
                    "Subgroup": lbl, "n": d["n"],
                    "MAE (mo.)": round(d["mae"], 3), "RMSE (mo.)": round(d["rmse"], 3),
                    "Acc ≤6m (%)": round(d["acc_6mo"], 2), "Acc ≤12m (%)": round(d["acc_12mo"], 2),
                    "Mean Error (mo.)": round(d.get("mean_error", 0.0), 3),
                    "Protocol": split_protocol,
                })
        _write_table_formats("table5_subgroup_analysis", sg_rows, [ptab_dir, paper_tab_dir])
        pd.DataFrame(sg_rows).to_csv(eval_dir / "subgroup_metrics.csv", index=False)

        # Uncertainty Table 6 + CSV/JSON
        cal = eval_rep.get("calibration", {})
        ic = eval_rep.get("interval_calibration", {})
        unc_payload = {"run_id": run_id, "split": split, "split_protocol": split_protocol,
                       "calibration": cal, "interval_calibration": ic}
        (eval_dir / "uncertainty_metrics.json").write_text(json.dumps(unc_payload, indent=2))
        t6_rows = ic.get("levels", [])
        if t6_rows:
            _write_table_formats("table6_uncertainty_evaluation", t6_rows, [ptab_dir, paper_tab_dir])
            pd.DataFrame(t6_rows).to_csv(eval_dir / "calibration_intervals.csv", index=False)
        complete_items.extend(["results/evaluation/test_metrics.json", "results/evaluation/subgroup_metrics.csv", "results/evaluation/uncertainty_metrics.json"])

    # 5. Collect Table V & Controlled Baselines + Bootstrap Significance (Table 3, 4, 7, 8)
    col = collect(str(runs_root), split)
    (results_root / "results.json").write_text(json.dumps(col, indent=2))
    (results_root / "tables.md").write_text(collect_markdown(col), encoding="utf-8")

    ab_rows = []
    full_mae = (col["ablation"].get("Full OSGA-Net") or {}).get("mae")
    for lbl, v in col["ablation"].items():
        if v is None:
            ab_rows.append({"Configuration": lbl, "Status": "Pending", "MAE": "Pending", "RMSE": "Pending", "Acc6": "Pending", "Acc12": "Pending", "CI95": "Pending", "Delta vs Full (%)": "Pending"})
        else:
            delta = round(((v["mae"] - full_mae) / full_mae) * 100.0, 2) if (full_mae and v["mae"] is not None) else 0.0
            ci_s = f"[{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]" if v.get("ci95") else "—"
            ab_rows.append({
                "Configuration": lbl, "Status": "Evaluated",
                "MAE": round(v["mae"], 3), "RMSE": round(v["rmse"], 3),
                "Acc6": round(v["acc6"], 2), "Acc12": round(v["acc12"], 2),
                "CI95": ci_s, "Delta vs Full (%)": delta, "Protocol": split_protocol,
            })
    _write_table_formats("table4_ablation_study", ab_rows, [ptab_dir, paper_tab_dir])
    pd.DataFrame(ab_rows).to_csv(eval_dir / "ablation_results.csv", index=False)
    pd.DataFrame(ab_rows).to_csv(ptab_dir / "ablation_table.csv", index=False)

    # Table 3: Main model evaluation (6 controlled baselines + OSGA-Net)
    t3_rows = []
    for lbl, dname in BASELINES:
        v = col["baselines"].get(lbl)
        if v is None:
            t3_rows.append({"Model": lbl, "Status": "Pending - run train.py", "MAE": "Pending", "RMSE": "Pending", "Acc ≤6m (%)": "Pending", "Acc ≤12m (%)": "Pending", "Protocol": split_protocol})
            pending_items.append(f"Baseline {lbl} ({dname})")
        else:
            t3_rows.append({
                "Model": lbl, "Status": "Evaluated",
                "MAE": round(v["mae"], 3), "RMSE": round(v["rmse"], 3),
                "Acc ≤6m (%)": round(v["acc6"], 2), "Acc ≤12m (%)": round(v["acc12"], 2), "Protocol": split_protocol,
            })
    if eval_rep and eval_rep.get("overall"):
        ov = eval_rep["overall"]
        t3_rows.append({
            "Model": f"OSGA-Net ({run_id})", "Status": "Evaluated",
            "MAE": round(ov["mae"], 3), "RMSE": round(ov["rmse"], 3),
            "Acc ≤6m (%)": round(ov["acc_6mo"], 2), "Acc ≤12m (%)": round(ov["acc_12mo"], 2), "Protocol": split_protocol,
        })
    _write_table_formats("table3_main_model_evaluation", t3_rows, [ptab_dir, paper_tab_dir])
    pd.DataFrame(t3_rows).to_csv(eval_dir / "baseline_comparison.csv", index=False)
    pd.DataFrame(t3_rows).to_csv(ptab_dir / "comparison_table.csv", index=False)

    # Table 7: Published literature separated from controlled evaluation
    t7_rows = [{**r, "Source Protocol": "Published RSNA 200-test (literature)"} for r in LITERATURE_TABLE]
    if eval_rep and eval_rep.get("overall"):
        t7_rows.append({"method": f"OSGA-Net ({run_id})", "year": 2026, "mae": round(eval_rep["overall"]["mae"], 2), "ref": f"Measured ({split}, {split_protocol})", "Source Protocol": split_protocol})
    _write_table_formats("table7_literature_comparison", t7_rows, [ptab_dir, paper_tab_dir])

    # Table 8: Paired Bootstrap (1,000 resamples) against completed baselines
    boot_rows = []
    if not preds_df.empty:
        a_df = preds_df.set_index("id")
        for lbl, dname in BASELINES:
            bp = runs_root / dname / f"preds_{split}.csv"
            if not bp.is_file():
                boot_rows.append({"Comparison": f"{run_id} vs {lbl}", "Status": "Pending", "N": None, "MAE Diff (OSGA - Base)": "Pending", "95% CI": "Pending", "Significant (Excludes 0)": "Pending"})
                continue
            b_df = pd.read_csv(bp).set_index("id")
            ids = a_df.index.intersection(b_df.index)
            ea = (a_df.loc[ids, "true"] - a_df.loc[ids, "pred"]).abs()
            eb = (b_df.loc[ids, "true"] - b_df.loc[ids, "pred"]).abs()
            pb = metrics.paired_bootstrap(ea, eb, n=1000, seed=0)
            boot_rows.append({
                "Comparison": f"{run_id} vs {lbl}",
                "Baseline Dir": dname,
                "Status": "Evaluated",
                "N": pb["n_samples"],
                "OSGA MAE": round(float(ea.mean()), 3),
                "Baseline MAE": round(float(eb.mean()), 3),
                "MAE Diff (OSGA - Base)": round(pb["mean_diff"], 3),
                "95% CI Low": round(pb["ci95"][0], 3),
                "95% CI High": round(pb["ci95"][1], 3),
                "CI95 Text": f"[{pb['ci95'][0]:.3f}, {pb['ci95'][1]:.3f}]",
                "Significant (Excludes 0)": pb["significant"],
            })
    _write_table_formats("table8_statistical_significance", boot_rows, [ptab_dir, paper_tab_dir])
    pd.DataFrame(boot_rows).to_csv(eval_dir / "bootstrap_results.csv", index=False)
    (eval_dir / "bootstrap_results.json").write_text(json.dumps({"run_id": run_id, "split": split, "resamples": 1000, "comparisons": boot_rows}, indent=2))

    # Multi-sheet XLSX workbook
    wb_sheets = [
        ("Table1_Dataset", [list(t1_rows[0].keys())] + [list(r.values()) for r in t1_rows]),
        ("Table2_Config", [list(t2_rows[0].keys())] + [list(r.values()) for r in t2_rows]),
        ("Table3_Baselines", [list(t3_rows[0].keys())] + [list(r.values()) for r in t3_rows]),
        ("Table4_Ablations", [list(ab_rows[0].keys())] + [list(r.values()) for r in ab_rows]),
        ("Table5_Subgroups", [list(sg_rows[0].keys())] + [list(r.values()) for r in sg_rows] if sg_rows else [["Status"], ["Pending"]]),
        ("Table6_Calibration", [list(t6_rows[0].keys())] + [list(r.values()) for r in t6_rows] if t6_rows else [["Status"], ["Pending"]]),
        ("Table7_Literature", [list(t7_rows[0].keys())] + [list(r.values()) for r in t7_rows]),
        ("Table8_Bootstrap", [list(boot_rows[0].keys())] + [list(r.values()) for r in boot_rows] if boot_rows else [["Status"], ["Pending"]]),
    ]
    save_xlsx(wb_sheets, paper_tab_dir / "osga_net_ieee_tables.xlsx")
    complete_items.append("results/paper/tables/osga_net_ieee_tables.xlsx")

    # 6. Figures (300 DPI PNG + PDF)
    pf.plot_architecture([vis_dir / "architecture_diagram.png", paper_fig_dir / "fig1_architecture.png"], img_size=img_size)
    pf.plot_training_curves(hist, run_id, split_protocol, vis_dir, stage1_dir, stage2_dir, paper_fig_dir)
    if not preds_df.empty and eval_rep:
        pf.plot_evaluation_figures(preds_df, eval_rep, run_id, split, split_protocol, vis_dir, paper_fig_dir)
        pf.plot_uncertainty_calibration(eval_rep, run_id, split, split_protocol, vis_dir, paper_fig_dir)
        pf.plot_ablation_and_subgroups_and_baselines(col, eval_rep, split, split_protocol, vis_dir, paper_fig_dir)

    ckpt_best = run_dir / "best.pt"
    if ckpt_best.is_file() and not splits_df.empty:
        sub_samples = splits_df[splits_df.split == split]
        if sub_samples.empty:
            sub_samples = splits_df[splits_df.split == "val"]
        # Pick 3 stratified sample rows (young/mid/adolescent) if available
        sub_sorted = sub_samples.sort_values("boneage")
        idxs = [int(len(sub_sorted) * f) for f in (0.15, 0.50, 0.85)] if len(sub_sorted) >= 3 else list(range(len(sub_sorted)))
        sample_rows = [sub_sorted.iloc[i].to_dict() for i in idxs]
        predictor = BoneAgePredictor(str(ckpt_best))
        pf.extract_and_plot_sample_xai(predictor, sample_rows, vis_dir, stage1_dir, paper_fig_dir)
        complete_items.append("results/visualizations (landmarks, heatmaps, GAT, FiLM, ordinal PMF)")

    # 7. PDF Summary Report via ReportLab
    pdf_path = paper_rep_dir / "osga_net_report.pdf"
    _build_pdf_report(pdf_path, run_id, split, split_protocol, t1_rows, t2_rows, ab_rows, t3_rows, sg_rows, t6_rows, paper_fig_dir)
    complete_items.append(str(pdf_path.relative_to(ROOT)))

    summary = {"run_id": run_id, "split": split, "split_protocol": split_protocol, "complete": complete_items, "pending": pending_items}
    (results_root / "paper" / "export_manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def _build_pdf_report(pdf_path: Path, run_id: str, split: str, split_protocol: str,
                      t1: list, t2: list, t4: list, t3: list, t5: list, t6: list, fig_dir: Path):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    story = [
        Paragraph("OSGA-Net Experimental Results & Verification Report", styles["Title"]),
        Paragraph(f"Primary Run: <b>{run_id}</b> | Split: <b>{split}</b> | Protocol Tag: <b>{split_protocol}</b>", styles["Normal"]),
        Spacer(1, 10),
    ]

    def add_tbl(title: str, rows: list[dict]):
        if not rows:
            return
        story.append(Paragraph(title, styles["Heading2"]))
        cols = list(rows[0].keys())
        data = [cols] + [[str(r.get(c, ""))[:42] for c in cols] for r in rows]
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ]))
        story.extend([t, Spacer(1, 10)])

    add_tbl("Table 1 — Dataset Distribution (Manifest vs Table II Reference)", t1)
    add_tbl("Table 2 — Training Configuration (Actual vs Paper Spec)", t2)
    add_tbl("Table 3 — Controlled Baselines & Main Model Evaluation", t3)
    add_tbl("Table 4 — Table V Ablation Study", t4)
    add_tbl("Table 5 — Sex & Age-Band Subgroup Analysis", t5)
    add_tbl("Table 6 — Uncertainty Interval Calibration (50%–95%)", t6)

    story.append(PageBreak())
    story.append(Paragraph("Generated 300-DPI Publication Figures", styles["Heading2"]))
    for fp in sorted(fig_dir.glob("*.png")):
        story.append(Paragraph(fp.stem.replace("_", " ").title(), styles["Heading4"]))
        story.append(RLImage(str(fp), width=6.6 * inch, height=3.1 * inch, kind="proportional"))
        story.append(Spacer(1, 8))
    doc.build(story)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ablation_osga_full")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--root", default=str(ROOT / "runs"))
    a = ap.parse_args()
    export_all(a.run, a.split, runs_root=Path(a.root))
