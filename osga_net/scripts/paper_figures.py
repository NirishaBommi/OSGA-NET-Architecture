"""Generate IEEE publication-grade figures (300 DPI PNG + PDF) strictly from real OSGA-Net runs and predictions."""
from __future__ import annotations
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import cv2
import torch

from osga.dataset import prepare_image, preprocess_hand_radiograph, read_gray, to_tensor
from osga.landmarks import EDGES, LANDMARK_SPECS, NODE_NAMES, template_landmarks

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

SHORT_NAMES = [
    "Radius", "Ulna", "Carpal(SL)", "Capitate", "Hamate", "Triq.",
    "MC1", "MC2", "MC3", "MC4", "MC5", "PhThumb", "PhMid",
]


def save_dual(fig, paths: list[Path], also_pdf: bool = True):
    for p in paths:
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=300)
        if also_pdf and p.suffix.lower() == ".png":
            fig.savefig(str(p.with_suffix(".pdf")))
    plt.close(fig)


def plot_architecture(out_paths: list[Path], img_size: int = 384):
    hf = img_size // 32
    hh = img_size // 8
    fig, ax = plt.subplots(figsize=(7.16, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    boxes = [
        (0.3, 4.4, 1.8, 1.1, "#e8f0fe", "#1a73e8", f"Hand X-ray\n(CLAHE square)\n3 × {img_size} × {img_size}"),
        (2.5, 4.4, 2.0, 1.1, "#e6f4ea", "#1e8e3e", f"EfficientNetV2-S\nShared Backbone\n1280 × {hf} × {hf}"),
        (5.0, 4.6, 2.2, 1.0, "#fef7e0", "#f9ab00", f"Landmark Head\nHeatmaps: 13 × {hh} × {hh}\nSoft-Argmax (β=30)"),
        (5.0, 3.0, 2.2, 1.0, "#e8f0fe", "#1967d2", "Heatmap RoIAlign\n+ Coord Embed\n13 × 1280 nodes"),
        (0.3, 2.8, 2.1, 1.0, "#fce8e6", "#d93025", "Clinical Metadata\nSex (+ Chron Age)\nMLP: 3 → 64 → 128"),
        (2.7, 2.8, 1.9, 1.0, "#fce8e6", "#d93025", "Per-Node FiLM\nv' = (1+γ)⊙v + β\n13 × 1280"),
        (2.7, 1.2, 2.4, 1.1, "#f3e8fd", "#8430ce", "Structural GAT (Pure PyTorch)\n2 Layers × 4 Heads (20 edges)\n13 × 1024 → Readout 1024"),
        (5.6, 1.2, 2.2, 1.1, "#e6f4ea", "#1e8e3e", "Ordinal Regression\n228 Monthly Softmax\nKL + 0.3×Heatmap MSE"),
        (8.1, 1.2, 1.6, 1.1, "#e8f5e9", "#0f9d58", "Expected Age\nμ = Σ k·p(k)\nσ = √Var(p)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                       facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1f2937")

    arrows = [
        ((2.1, 4.95), (2.5, 4.95)),
        ((4.5, 5.10), (5.0, 5.10)),
        ((4.5, 4.60), (5.0, 3.55)),
        ((6.1, 4.60), (6.1, 4.00)),
        ((2.4, 3.30), (2.7, 3.30)),
        ((5.0, 3.30), (4.6, 3.30)),
        ((3.65, 2.80), (3.65, 2.30)),
        ((5.1, 1.75), (5.6, 1.75)),
        ((7.8, 1.75), (8.1, 1.75)),
    ]
    for s, e in arrows:
        ax.annotate("", xy=e, xytext=s, arrowprops=dict(arrowstyle="->", color="#4b5563", lw=1.3))

    ax.set_title(
        f"OSGA-Net Implemented Architecture (Verified Shapes: Input 3×{img_size}×{img_size}, Heatmaps 13×{hh}×{hh})",
        fontsize=9.5, fontweight="bold", pad=8,
    )
    save_dual(fig, out_paths)


def plot_training_curves(history: list[dict], run_id: str, split_proto: str, vis_dir: Path, stage1_dir: Path, stage2_dir: Path, paper_fig_dir: Path):
    df = pd.DataFrame(history or [])
    s1 = df[df["stage"] == 1] if not df.empty and "stage" in df.columns else pd.DataFrame()
    s2 = df[df["stage"] == 2] if not df.empty and "stage" in df.columns else pd.DataFrame()

    # Dedicated Stage 1 curve
    fig1, ax1 = plt.subplots(figsize=(3.5, 2.7))
    if not s1.empty:
        ax1.plot(s1["epoch"], s1["train_loss"], marker="o", ms=3.5, label="Train Heatmap MSE")
        if "val_heatmap_mse" in s1.columns and s1["val_heatmap_mse"].notna().any():
            ax1.plot(s1["epoch"], s1["val_heatmap_mse"], marker="s", ms=3.5, label="Val Heatmap MSE")
        ax1.legend()
        ax1.set_xlabel("Stage 1 Epoch")
        ax1.set_ylabel("MSE Loss")
        ax1.grid(alpha=0.25)
        ax1.set_title(f"Stage 1 Landmark Loss ({run_id})")
    else:
        ax1.text(0.5, 0.5, "Stage 1 not run separately in this run\n(Initialized or no-landmark)", ha="center", va="center")
        ax1.axis("off")
    save_dual(fig1, [vis_dir / "training_curves" / "stage1_loss_curve.png", stage1_dir / "stage1_loss_curve.png"])

    # Dedicated Stage 2 loss & MAE curves
    fig2, ax2 = plt.subplots(figsize=(3.5, 2.7))
    if not s2.empty:
        ax2.plot(s2["epoch"], s2["train_loss"], marker="o", ms=3, label="Train Total Loss")
        if "val_loss" in s2.columns and s2["val_loss"].notna().any():
            ax2.plot(s2["epoch"], s2["val_loss"], marker="s", ms=3, label="Val Total Loss")
        ax2.legend()
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.grid(alpha=0.25)
        ax2.set_title(f"Stage 2 Joint Loss ({run_id})")
    else:
        ax2.text(0.5, 0.5, "Pending Stage 2 training data", ha="center", va="center")
        ax2.axis("off")
    save_dual(fig2, [vis_dir / "training_curves" / "stage2_loss_curve.png", stage2_dir / "stage2_loss_curve.png"])

    fig3, ax3 = plt.subplots(figsize=(3.5, 2.7))
    if not s2.empty and "val_mae" in s2.columns:
        ax3.plot(s2["epoch"], s2["val_mae"], color="#1a73e8", marker="o", ms=3.5, label="Val MAE (months)")
        if "val_rmse" in s2.columns and s2["val_rmse"].notna().any():
            ax3.plot(s2["epoch"], s2["val_rmse"], color="#e37400", linestyle="--", ms=3, label="Val RMSE (months)")
        ax3.legend()
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Error (months)")
        ax3.grid(alpha=0.25)
        ax3.set_title(f"Validation MAE Progression ({run_id})")
    else:
        ax3.text(0.5, 0.5, "Pending Stage 2 validation MAE", ha="center", va="center")
        ax3.axis("off")
    save_dual(fig3, [vis_dir / "training_curves" / "stage2_mae_curve.png", stage2_dir / "stage2_mae_curve.png"])

    # Combined IEEE double-column figure
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
    if not s1.empty:
        axes[0].plot(s1["epoch"], s1["train_loss"], marker="o", ms=3, color="#d93025", label="Stage 1 Train Loss")
    if not s2.empty:
        axes[0].plot(s2["epoch"], s2["train_loss"], marker="o", ms=3, color="#1a73e8", label="Stage 2 Train Loss")
        if "val_loss" in s2.columns and s2["val_loss"].notna().any():
            axes[0].plot(s2["epoch"], s2["val_loss"], marker="s", ms=3, color="#1e8e3e", label="Stage 2 Val Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].grid(alpha=0.25); axes[0].legend()
    axes[0].set_title("(a) Training / Validation Loss")

    if not s2.empty and "val_mae" in s2.columns:
        axes[1].plot(s2["epoch"], s2["val_mae"], marker="o", ms=3.5, color="#1a73e8", label="Val MAE")
        if "val_rmse" in s2.columns and s2["val_rmse"].notna().any():
            axes[1].plot(s2["epoch"], s2["val_rmse"], linestyle="--", color="#e37400", label="Val RMSE")
        axes[1].legend()
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Error (months)"); axes[1].grid(alpha=0.25)
    axes[1].set_title("(b) Stage 2 Validation Error")
    fig.suptitle(f"Training Curves — {run_id} [{split_proto}]", fontsize=9.5, fontweight="bold")
    save_dual(fig, [
        vis_dir / "training_curves" / "training_curves.png",
        vis_dir / "training_curves.png",
        paper_fig_dir / "fig2_training_curves.png",
    ])


def _export_gat_matrices(gat_attn: list[np.ndarray], sid: str, vis_dir: Path):
    ga_dir = vis_dir / "graph_attention"
    mat_dir = ga_dir / "attention_matrices"
    mat_dir.mkdir(parents=True, exist_ok=True)
    edge_set = {(min(u, v), max(u, v)) for u, v in EDGES}
    rows = []
    for li, layer_mat in enumerate(gat_attn):
        # layer_mat: (H, 13, 13)
        mean_mat = layer_mat.mean(axis=0)
        pd.DataFrame(np.round(mean_mat, 5), index=SHORT_NAMES, columns=SHORT_NAMES).to_csv(
            mat_dir / f"layer{li + 1}_mean.csv"
        )
        for hi in range(layer_mat.shape[0]):
            h_mat = layer_mat[hi]
            pd.DataFrame(np.round(h_mat, 5), index=SHORT_NAMES, columns=SHORT_NAMES).to_csv(
                mat_dir / f"layer{li + 1}_head{hi + 1}.csv"
            )
            for i in range(13):
                for j in range(13):
                    w = float(h_mat[i, j])
                    if w > 0.0:
                        rows.append({
                            "sample_id": sid,
                            "layer": li + 1,
                            "head": hi + 1,
                            "src_node": i,
                            "src_name": NODE_NAMES[i],
                            "dst_node": j,
                            "dst_name": NODE_NAMES[j],
                            "is_self_loop": i == j,
                            "is_anatomical_edge": (min(i, j), max(i, j)) in edge_set,
                            "weight": round(w, 6),
                        })
    pd.DataFrame(rows).to_csv(ga_dir / "attention_weights.csv", index=False)


def _export_film_cohort(predictor, rows: list[dict], vis_dir: Path, paper_fig_dir: Path):
    if not getattr(predictor.model, "use_film", False) or not rows:
        return
    film_dir = vis_dir / "film_visualizations"
    film_dir.mkdir(parents=True, exist_ok=True)
    gamma_rows, beta_rows, norm_rows = [], [], []
    with torch.no_grad():
        for r in rows[:16]:
            img_path = Path(str(r.get("path", "")))
            if not img_path.is_file():
                continue
            gray = read_gray(str(img_path))
            sq, _ = prepare_image(gray, predictor.size)
            x = to_tensor(sq).unsqueeze(0).to(predictor.dev)
            true_age = float(r.get("boneage", np.nan))
            actual_male = int(r.get("male", 1))
            for sex_val, sex_lbl in ((1, "male"), (0, "female")):
                mt = torch.tensor([float(sex_val)], device=predictor.dev)
                zt = torch.zeros_like(mt)
                o = predictor.model(x, mt, zt, zt, return_aux=True)
                if o.get("film_gamma") is None or o.get("film_beta") is None:
                    continue
                g = o["film_gamma"][0].detach().cpu().numpy()   # (13, D)
                b = o["film_beta"][0].detach().cpu().numpy()    # (13, D)
                pre_n = o["pre_film_norm"][0].detach().cpu().numpy() if o.get("pre_film_norm") is not None else None
                post_n = o["post_film_norm"][0].detach().cpu().numpy() if o.get("post_film_norm") is not None else None
                age_band = "unknown"
                if not np.isnan(true_age):
                    thresh = 156.0 if sex_val == 1 else 132.0
                    age_band = "younger" if true_age <= thresh else "older"
                for ni in range(len(NODE_NAMES)):
                    gn, bn = g[ni], b[ni]
                    gamma_rows.append({
                        "sample_id": str(r["id"]),
                        "actual_sex": "male" if actual_male else "female",
                        "eval_sex": sex_lbl,
                        "true_age_months": None if np.isnan(true_age) else round(true_age, 1),
                        "age_band": age_band,
                        "node_id": ni,
                        "node_name": NODE_NAMES[ni],
                        "gamma_mean": round(float(gn.mean()), 6),
                        "gamma_std": round(float(gn.std()), 6),
                        "gamma_min": round(float(gn.min()), 6),
                        "gamma_max": round(float(gn.max()), 6),
                        "gamma_l2": round(float(np.linalg.norm(gn)), 5),
                    })
                    beta_rows.append({
                        "sample_id": str(r["id"]),
                        "actual_sex": "male" if actual_male else "female",
                        "eval_sex": sex_lbl,
                        "true_age_months": None if np.isnan(true_age) else round(true_age, 1),
                        "age_band": age_band,
                        "node_id": ni,
                        "node_name": NODE_NAMES[ni],
                        "beta_mean": round(float(bn.mean()), 6),
                        "beta_std": round(float(bn.std()), 6),
                        "beta_min": round(float(bn.min()), 6),
                        "beta_max": round(float(bn.max()), 6),
                        "beta_l2": round(float(np.linalg.norm(bn)), 5),
                    })
                    if pre_n is not None and post_n is not None:
                        norm_rows.append({
                            "sample_id": str(r["id"]),
                            "eval_sex": sex_lbl,
                            "age_band": age_band,
                            "node_id": ni,
                            "node_name": SHORT_NAMES[ni],
                            "pre_norm": float(pre_n[ni]),
                            "post_norm": float(post_n[ni]),
                        })
    if not gamma_rows:
        return
    gdf = pd.DataFrame(gamma_rows)
    bdf = pd.DataFrame(beta_rows)
    ndf = pd.DataFrame(norm_rows)
    gdf.to_csv(film_dir / "gamma_values.csv", index=False)
    bdf.to_csv(film_dir / "beta_values.csv", index=False)

    # Gamma & Beta 13-node heatmaps (Sex x 13 Nodes mean values)
    for tag, src_df, col_key, cmap, title in (
        ("gamma_heatmap", gdf, "gamma_mean", "coolwarm", "Mean FiLM Scale (γ) by Node & Conditioned Sex"),
        ("beta_heatmap", bdf, "beta_mean", "PuOr", "Mean FiLM Shift (β) by Node & Conditioned Sex"),
    ):
        piv = src_df.groupby(["eval_sex", "node_id"])[col_key].mean().unstack("node_id")
        piv = piv.reindex(index=[k for k in ("female", "male") if k in piv.index], columns=range(13))
        fig, ax = plt.subplots(figsize=(7.16, 2.2))
        vabs = max(1e-4, float(np.abs(piv.to_numpy()).max()))
        im = ax.imshow(piv.to_numpy(), cmap=cmap, aspect="auto", vmin=-vabs, vmax=vabs)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([s.capitalize() for s in piv.index])
        ax.set_xticks(range(13))
        ax.set_xticklabels(SHORT_NAMES, rotation=28, ha="right")
        ax.set_title(title, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        save_dual(fig, [film_dir / f"{tag}.png"])

    # Age & sex FiLM L2 comparison figure + Fig 11 summary
    if not ndf.empty:
        fig_ag, axes_ag = plt.subplots(1, 2, figsize=(7.16, 2.8))
        grp_sex = ndf.groupby(["eval_sex", "node_id"])[["pre_norm", "post_norm"]].mean()
        xi = np.arange(13)
        if "female" in grp_sex.index.get_level_values(0):
            axes_ag[0].plot(xi, grp_sex.loc["female", "pre_norm"].reindex(range(13)), color="#64748b", linestyle="--", label="Pre-FiLM")
            axes_ag[0].plot(xi, grp_sex.loc["female", "post_norm"].reindex(range(13)), marker="o", ms=3, color="#ec4899", label="Post-FiLM (Female)")
        if "male" in grp_sex.index.get_level_values(0):
            axes_ag[0].plot(xi, grp_sex.loc["male", "post_norm"].reindex(range(13)), marker="s", ms=3, color="#2563eb", label="Post-FiLM (Male)")
        axes_ag[0].set_xticks(xi); axes_ag[0].set_xticklabels(SHORT_NAMES, rotation=32, ha="right", fontsize=6.5)
        axes_ag[0].set_ylabel("Mean L2 Norm"); axes_ag[0].set_title("(a) Sex Conditioning Across Nodes"); axes_ag[0].legend(fontsize=6.5); axes_ag[0].grid(alpha=0.25)

        band_stats = ndf[ndf["age_band"].isin(["younger", "older"])].groupby(["eval_sex", "age_band"])[["pre_norm", "post_norm"]].mean()
        b_labels, b_vals = [], []
        for s_lbl in ("female", "male"):
            for ab in ("younger", "older"):
                if (s_lbl, ab) in band_stats.index:
                    b_labels.append(f"{s_lbl[:1].upper()} {ab}")
                    b_vals.append(float(band_stats.loc[(s_lbl, ab), "post_norm"]))
        axes_ag[1].bar(b_labels, b_vals, color=["#f472b6", "#db2777", "#60a5fa", "#2563eb"][:len(b_labels)])
        axes_ag[1].set_ylabel("Mean Post-FiLM ||v'||"); axes_ag[1].set_title("(b) Sex × Pubertal Band Norms"); axes_ag[1].grid(axis="y", alpha=0.25)
        fig_ag.suptitle("FiLM Metadata Conditioning Analysis (Actual Forward Features)", fontsize=9.5, fontweight="bold")
        save_dual(fig_ag, [film_dir / "film_pre_post_age_groups.png", paper_fig_dir / "fig11_film_conditioning.png"])


def extract_and_plot_sample_xai(predictor, sample_rows: list[dict], vis_dir: Path, stage1_dir: Path, paper_fig_dir: Path, cohort_rows: list[dict] | None = None):
    """Run real forward passes on representative sample rows to plot landmarks, 48x48 heatmaps, GAT, FiLM, Ordinal PMF."""
    if predictor is None or not sample_rows:
        return None
    showcase_meta = None
    lm_coord_rows = []
    comb_dir = vis_dir / "landmark_heatmaps" / "combined_heatmaps"
    ind_dir = vis_dir / "landmark_heatmaps" / "individual_heatmaps"
    comb_dir.mkdir(parents=True, exist_ok=True)
    ind_dir.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(sample_rows[:6]):
        sid = str(r["id"])
        img_path = Path(str(r["path"]))
        if not img_path.is_file():
            continue
        gray = read_gray(str(img_path))
        h_orig, w_orig = gray.shape[:2]
        sq, meta_tr = preprocess_hand_radiograph(gray, img_size=predictor.size)
        pseudo_lm = template_landmarks(sq)

        # Real model tensor forward
        x = to_tensor(sq).unsqueeze(0).to(predictor.dev)
        male_t = torch.tensor([float(r.get("male", 1))], device=predictor.dev)
        with torch.no_grad():
            o = predictor.model(x, male_t, torch.zeros_like(male_t), torch.zeros_like(male_t), return_aux=True)

        coords = o["coords"][0].detach().cpu().numpy() if o.get("coords") is not None else None
        heat = o["heat"][0].detach().cpu().numpy() if o.get("heat") is not None else None  # (13, 48, 48)
        weights = o["node_weights"][0].detach().cpu().numpy() if o.get("node_weights") is not None else np.ones(13) / 13.0
        probs = o["probs"][0].detach().cpu().numpy() if o.get("probs") is not None else None
        c_std = o["coords_std"][0].detach().cpu().numpy() if o.get("coords_std") is not None else None
        c_ent = o["coords_entropy"][0].detach().cpu().numpy() if o.get("coords_entropy") is not None else None
        pred_age = float(o["pred"][0])
        std_age = float(o["std"][0])
        true_age = float(r.get("boneage", np.nan))
        gat_attn = [a[0].detach().cpu().numpy() for a in o.get("gat_attention", [])]

        if coords is not None:
            orig_px = meta_tr.to_original_px(coords)
            for ni in range(len(NODE_NAMES)):
                spec = LANDMARK_SPECS[ni]
                lm_coord_rows.append({
                    "sample_id": sid,
                    "orig_width": int(w_orig),
                    "orig_height": int(h_orig),
                    "node_id": ni,
                    "internal_name": NODE_NAMES[ni],
                    "display_name": spec["display_name"],
                    "region_group": spec["region_group"],
                    "pred_x_norm": round(float(coords[ni, 0]), 5),
                    "pred_y_norm": round(float(coords[ni, 1]), 5),
                    "pred_x_orig_px": round(float(orig_px[ni, 0]), 2),
                    "pred_y_orig_px": round(float(orig_px[ni, 1]), 2),
                    "pseudo_x_norm": round(float(pseudo_lm[ni, 0]), 5),
                    "pseudo_y_norm": round(float(pseudo_lm[ni, 1]), 5),
                    "raw_peak_activation": round(float(heat[ni].max()), 5) if heat is not None else None,
                    "spatial_std_norm": round(float(c_std[ni]), 5) if c_std is not None else None,
                    "entropy_norm": round(float(c_ent[ni]), 5) if c_ent is not None else None,
                    "readout_weight": round(float(weights[ni]), 5),
                })

        # Save dedicated combined heatmap for sample
        if heat is not None:
            agg_heat = np.maximum(heat.max(axis=0), 0.0)
            up = cv2.resize(agg_heat, (predictor.size, predictor.size), interpolation=cv2.INTER_CUBIC)
            up_u8 = np.uint8(255.0 * (up - up.min()) / max(1e-6, up.max() - up.min()))
            cm = cv2.applyColorMap(up_u8, cv2.COLORMAP_JET)
            bg = cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(comb_dir / f"combined_heatmap_{sid}.png"), cv2.addWeighted(bg, 0.55, cm, 0.45, 0))

        # Save Stage 1 landmark localization + heatmap figure for top 3 samples
        if idx < 3:
            fig_lm, axes = plt.subplots(1, 3, figsize=(7.16, 2.7))
            axes[0].imshow(sq, cmap="gray")
            axes[0].set_title(f"(a) CLAHE X-ray ID {sid}")
            axes[0].axis("off")

            axes[1].imshow(sq, cmap="gray")
            axes[1].scatter(pseudo_lm[:, 0] * predictor.size, pseudo_lm[:, 1] * predictor.size, s=22, c="#00e5ff", marker="x", label="Otsu Template (Weak)")
            if coords is not None:
                axes[1].scatter(coords[:, 0] * predictor.size, coords[:, 1] * predictor.size, s=26, c="#ff5722", marker="o", label="Predicted Centers")
            axes[1].legend(loc="lower right", fontsize=6.5)
            axes[1].set_title("(b) Pseudo vs Predicted Landmarks")
            axes[1].axis("off")

            axes[2].imshow(sq, cmap="gray")
            if heat is not None:
                agg_heat = np.maximum(heat.max(axis=0), 0.0)
                up = cv2.resize(agg_heat, (predictor.size, predictor.size), interpolation=cv2.INTER_CUBIC)
                up_norm = (up - up.min()) / max(1e-6, up.max() - up.min())
                axes[2].imshow(up_norm, cmap="jet", alpha=0.45)
            if coords is not None:
                for ni, (u, v) in enumerate(coords):
                    axes[2].scatter(u * predictor.size, v * predictor.size, s=18, c="white", edgecolors="black", lw=0.6)
                    axes[2].text(u * predictor.size + 4, v * predictor.size, str(ni), color="yellow", fontsize=6.2, fontweight="bold")
            axes[2].set_title(f"(c) Heatmaps ({heat.shape[1]}×{heat.shape[2]} Upsampled)" if heat is not None else "(c) Uniform Grid")
            axes[2].axis("off")

            fig_lm.suptitle(f"Anatomical Region Localization — RSNA ID {sid} (Pred {pred_age:.1f}m vs True {true_age:.1f}m)", fontsize=9, fontweight="bold")
            save_dual(fig_lm, [
                stage1_dir / "landmark_predictions" / f"landmark_{sid}.png",
                *([vis_dir / "landmark_overlays" / "landmark_localization.png", vis_dir / "landmark_localization.png", paper_fig_dir / "fig3_landmark_localization.png"] if idx == 0 else [])
            ], also_pdf=(idx == 0))

        # 13-channel heatmap grid + individual node overlays for showcase image
        if idx == 0 and heat is not None:
            fig_h, ax_h = plt.subplots(2, 7, figsize=(7.16, 2.8))
            ax_h = ax_h.flatten()
            for k in range(13):
                hm_k = cv2.resize(heat[k], (predictor.size, predictor.size), interpolation=cv2.INTER_CUBIC)
                ax_h[k].imshow(sq, cmap="gray")
                ax_h[k].imshow(np.maximum(hm_k, 0), cmap="inferno", alpha=0.55)
                ax_h[k].set_title(f"{k}: {SHORT_NAMES[k]}", fontsize=6.8)
                ax_h[k].axis("off")
                norm_k = (hm_k - hm_k.min()) / max(1e-6, hm_k.max() - hm_k.min())
                col_k = cv2.applyColorMap(np.uint8(255 * np.clip(norm_k, 0, 1)), cv2.COLORMAP_INFERNO)
                bg_k = cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR)
                cv2.imwrite(str(ind_dir / f"{sid}_node{k:02d}_{NODE_NAMES[k]}.png"), cv2.addWeighted(bg_k, 0.5, col_k, 0.5, 0))
            ax_h[13].axis("off")
            fig_h.suptitle(f"13 Predicted Landmark Heatmaps ({heat.shape[1]}×{heat.shape[2]}) — Sample {sid}", fontsize=9, fontweight="bold")
            save_dual(fig_h, [
                stage1_dir / "heatmaps" / f"heatmap_grid_{sid}.png",
                vis_dir / "landmark_heatmaps" / "heatmap_grid.png",
            ], also_pdf=False)

        if idx == 0:
            # Graph attention + matrix figures + CSV exports (if GAT exists)
            if coords is not None and gat_attn:
                _export_gat_matrices(gat_attn, sid, vis_dir)
                mean_l2 = gat_attn[-1].mean(axis=0)  # (13, 13)
                fig_g, ax_g = plt.subplots(figsize=(4.2, 4.2))
                ax_g.imshow(sq, cmap="gray", alpha=0.72)
                max_edge = max(1e-6, float(max(mean_l2[u, v] + mean_l2[v, u] for u, v in EDGES) * 0.5))
                for u, v in EDGES:
                    w_uv = 0.5 * float(mean_l2[u, v] + mean_l2[v, u])
                    x1, y1 = coords[u, 0] * predictor.size, coords[u, 1] * predictor.size
                    x2, y2 = coords[v, 0] * predictor.size, coords[v, 1] * predictor.size
                    lw = 0.8 + 4.2 * (w_uv / max_edge)
                    ax_g.plot([x1, x2], [y1, y2], color="#38bdf8", linewidth=lw, alpha=0.85)
                for ni, (u, v) in enumerate(coords):
                    sz = 55 + 320 * float(weights[ni])
                    ax_g.scatter(u * predictor.size, v * predictor.size, s=sz, c="#f97316", edgecolors="white", linewidths=1.0, zorder=4)
                    ax_g.text(u * predictor.size + 5, v * predictor.size - 4, SHORT_NAMES[ni], color="#fef08a", fontsize=6.5, fontweight="bold", zorder=5)
                ax_g.set_title(f"Anatomical Graph Attention Overlay — ID {sid}", fontsize=9, fontweight="bold")
                ax_g.axis("off")
                save_dual(fig_g, [
                    vis_dir / "graph_attention" / "anatomical_graph.png",
                    vis_dir / "anatomical_graph.png",
                    paper_fig_dir / "fig4_anatomical_graph.png",
                ])

                # 4-head + mean Layer 2 Attention Matrix
                l2 = gat_attn[-1]
                fig_a, ax_a = plt.subplots(1, 5, figsize=(7.16, 2.1))
                panels = [l2[h] for h in range(l2.shape[0])] + [mean_l2]
                titles = [f"Head {h+1}" for h in range(l2.shape[0])] + ["Layer 2 Mean"]
                for pi, (mat, ttl) in enumerate(zip(panels, titles)):
                    im = ax_a[pi].imshow(mat, cmap="viridis", vmin=0.0, vmax=float(max(0.25, mat.max())))
                    ax_a[pi].set_title(ttl, fontsize=7.5)
                    ax_a[pi].set_xticks(range(0, 13, 3)); ax_a[pi].set_yticks(range(0, 13, 3))
                fig_a.colorbar(im, ax=ax_a.ravel().tolist(), shrink=0.75, pad=0.015)
                fig_a.suptitle(f"GAT Layer-2 13×13 Attention Matrices — Sample {sid}", fontsize=9, fontweight="bold")
                save_dual(fig_a, [vis_dir / "graph_attention" / "attention_weights.png", vis_dir / "attention_weights.png"])

            # FiLM modulation Male vs Female comparison on the same image
            if getattr(predictor.model, "use_film", False):
                with torch.no_grad():
                    o_m = predictor.model(x, torch.ones(1, device=predictor.dev), torch.zeros(1, device=predictor.dev), torch.zeros(1, device=predictor.dev), return_aux=True)
                    o_f = predictor.model(x, torch.zeros(1, device=predictor.dev), torch.zeros(1, device=predictor.dev), torch.zeros(1, device=predictor.dev), return_aux=True)
                pre = o_m["pre_film_norm"][0].detach().cpu().numpy()
                pm = o_m["post_film_norm"][0].detach().cpu().numpy()
                pf = o_f["post_film_norm"][0].detach().cpu().numpy()
                fig_f, ax_f = plt.subplots(figsize=(6.8, 2.8))
                xi = np.arange(13)
                ax_f.bar(xi - 0.25, pre, width=0.25, label="Pre-FiLM ||v||", color="#94a3b8")
                ax_f.bar(xi, pm, width=0.25, label="Post-FiLM (Male)", color="#2563eb")
                ax_f.bar(xi + 0.25, pf, width=0.25, label="Post-FiLM (Female)", color="#ec4899")
                ax_f.set_xticks(xi); ax_f.set_xticklabels(SHORT_NAMES, rotation=30, ha="right")
                ax_f.set_ylabel("L2 Feature Norm"); ax_f.legend(); ax_f.grid(axis="y", alpha=0.25)
                ax_f.set_title(f"Per-Node FiLM Conditioning Effect (Male vs Female) — Sample {sid}")
                save_dual(fig_f, [vis_dir / "film_modulation.png", vis_dir / "film_visualizations" / "film_modulation.png"])

            # Ordinal distribution figure (Figure 7)
            if probs is not None:
                bins = np.arange(1, len(probs) + 1)
                cdf = np.cumsum(probs)
                p025 = float(bins[min(int(np.searchsorted(cdf, 0.025)), len(bins) - 1)])
                p975 = float(bins[min(int(np.searchsorted(cdf, 0.975)), len(bins) - 1)])
                fig_o, ax_o = plt.subplots(figsize=(5.5, 2.7))
                ax_o.bar(bins, probs, width=1.0, color="#3b82f6", alpha=0.8, label="Predicted PMF p(k)")
                ax_o.axvspan(p025, p975, color="#bfdbfe", alpha=0.45, label=f"95% Mass [{p025:.0f}, {p975:.0f}]m")
                ax_o.axvline(pred_age, color="#1d4ed8", lw=1.6, label=f"Expected μ = {pred_age:.1f}m (σ={std_age:.1f})")
                if not np.isnan(true_age):
                    w = np.exp(-0.5 * ((bins - true_age) / 6.0) ** 2)
                    w = w / w.sum()
                    ax_o.plot(bins, w, color="#ef4444", lw=1.3, linestyle="--", label=f"Gaussian Target (True {true_age:.0f}m, σ=6)")
                ax_o.set_xlim(max(1, min(pred_age, true_age if not np.isnan(true_age) else pred_age) - 45),
                              min(228, max(pred_age, true_age if not np.isnan(true_age) else pred_age) + 45))
                ax_o.set_xlabel("Bone Age Bin (months)"); ax_o.set_ylabel("Probability Mass"); ax_o.grid(alpha=0.25)
                ax_o.legend(fontsize=7)
                ax_o.set_title(f"228-Bin Ordinal Distribution Output — Sample {sid}")
                save_dual(fig_o, [
                    vis_dir / "prediction_plots" / "ordinal_distribution.png",
                    vis_dir / "ordinal_distribution.png",
                    paper_fig_dir / "fig7_ordinal_distribution.png",
                ])

            showcase_meta = {"sample_id": sid, "true_age": true_age, "pred_age": pred_age, "std": std_age}

    if lm_coord_rows:
        lc_df = pd.DataFrame(lm_coord_rows)
        lc_df.to_csv(stage1_dir / "landmark_coordinates.csv", index=False)
        node_summary = []
        for ni in range(len(NODE_NAMES)):
            sub_n = lc_df[lc_df["node_id"] == ni]
            node_summary.append({
                "node_id": ni,
                "internal_name": NODE_NAMES[ni],
                "display_name": LANDMARK_SPECS[ni]["display_name"],
                "region_group": LANDMARK_SPECS[ni]["region_group"],
                "mean_raw_peak_activation": round(float(sub_n["raw_peak_activation"].mean()), 4) if sub_n["raw_peak_activation"].notna().any() else None,
                "mean_spatial_std_norm": round(float(sub_n["spatial_std_norm"].mean()), 5) if sub_n["spatial_std_norm"].notna().any() else None,
                "mean_readout_weight": round(float(sub_n["readout_weight"].mean()), 5),
            })
        import json as _json
        (stage1_dir / "landmark_metrics.json").write_text(_json.dumps({
            "supervision_source": "template (Otsu bounding-box weak prior)",
            "ground_truth_available": False,
            "anatomical_accuracy_established": False,
            "note": "Official RSNA radiographs ship without expert coordinate labels; metrics summarize predicted dispersion and raw peak activations without claiming radiologist-verified localization accuracy.",
            "samples_exported": int(lc_df["sample_id"].nunique()),
            "per_landmark": node_summary,
        }, indent=2))

    _export_film_cohort(predictor, cohort_rows or sample_rows, vis_dir, paper_fig_dir)
    return showcase_meta


def plot_evaluation_figures(preds_df: pd.DataFrame, metrics_rep: dict, run_id: str, split: str, split_proto: str, vis_dir: Path, paper_fig_dir: Path):
    ov = metrics_rep.get("overall", {})
    # Predicted vs Actual Scatter
    fig_s, ax_s = plt.subplots(figsize=(4.2, 4.0))
    for sex_val, lbl, col in ((1, "Male", "#2563eb"), (0, "Female", "#db2777")):
        sub = preds_df[preds_df["male"].astype(int) == sex_val]
        if not sub.empty:
            ax_s.scatter(sub["true"], sub["pred"], s=10, alpha=0.5, label=lbl, color=col)
    lims = [0, 235]
    ax_s.plot(lims, lims, "r--", lw=1.3, label="Ideal (y = x)")
    ax_s.set_xlim(lims); ax_s.set_ylim(lims)
    ax_s.set_xlabel("Ground-Truth Bone Age (months)")
    ax_s.set_ylabel("Predicted Bone Age (months)")
    r_txt = f"{ov['pearson_r']:.3f}" if ov.get("pearson_r") is not None else "N/A"
    ax_s.set_title(f"Actual vs Predicted ({run_id}, {split})\nMAE={ov.get('mae', 0):.2f}m, RMSE={ov.get('rmse', 0):.2f}m, r={r_txt} [{split_proto}]", fontsize=8.3)
    ax_s.legend(); ax_s.grid(alpha=0.25)
    save_dual(fig_s, [
        vis_dir / "prediction_plots" / "predicted_vs_actual.png",
        vis_dir / "predicted_vs_actual.png",
        paper_fig_dir / "fig5_predicted_vs_actual.png",
    ])

    # Error distribution (Histogram + Sex box + Age Band)
    err = (preds_df["pred"] - preds_df["true"]).to_numpy(float)
    ae = np.abs(err)
    fig_e, axes_e = plt.subplots(1, 3, figsize=(7.16, 2.5))
    axes_e[0].hist(err, bins=32, color="#3b82f6", edgecolor="white", alpha=0.85)
    axes_e[0].axvline(0, color="#ef4444", linestyle="--", lw=1.2)
    axes_e[0].set_xlabel("Signed Error (pred − true, mo.)"); axes_e[0].set_ylabel("Count"); axes_e[0].set_title("(a) Residual Histogram")
    axes_e[0].grid(alpha=0.25)

    m_ae = ae[preds_df["male"].astype(int) == 1]
    f_ae = ae[preds_df["male"].astype(int) == 0]
    axes_e[1].boxplot([f_ae, m_ae], tick_labels=["Female", "Male"], showfliers=False)
    axes_e[1].set_ylabel("|Error| (months)"); axes_e[1].set_title("(b) Error by Sex"); axes_e[1].grid(axis="y", alpha=0.25)

    bins_age = [0, 72, 132, 168, 240]
    lbls_age = ["0–6y", "6–11y", "11–14y", "14–19y"]
    band_means = []
    for lo_b, hi_b in zip(bins_age[:-1], bins_age[1:]):
        mask = (preds_df["true"] >= lo_b) & (preds_df["true"] < hi_b)
        band_means.append(float(ae[mask].mean()) if mask.any() else 0.0)
    axes_e[2].bar(lbls_age, band_means, color="#0ea5e9")
    axes_e[2].set_ylabel("MAE (months)"); axes_e[2].set_title("(c) MAE by Age Band"); axes_e[2].grid(axis="y", alpha=0.25)
    fig_e.suptitle(f"Error Distribution — {run_id} ({split}) [{split_proto}]", fontsize=9, fontweight="bold")
    save_dual(fig_e, [
        vis_dir / "prediction_plots" / "error_distribution.png",
        vis_dir / "error_distribution.png",
        paper_fig_dir / "fig6_error_distribution.png",
    ])


def plot_uncertainty_calibration(metrics_rep: dict, run_id: str, split: str, split_proto: str, vis_dir: Path, paper_fig_dir: Path, preds_df: pd.DataFrame | None = None, eval_dir: Path | None = None):
    cal = metrics_rep.get("calibration", {})
    ic = metrics_rep.get("interval_calibration", {})
    rel = cal.get("reliability", [])
    lvls = ic.get("levels", [])

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))
    if rel:
        xs = [r["mean_std"] for r in rel]
        ys = [r["mean_abs_err"] for r in rel]
        axes[0].plot(xs, ys, "o-", color="#1a73e8", lw=1.8, label=f"Observed Bins (r={cal.get('pearson_std_vs_abs_err', 0):.3f})")
        mmax = max(max(xs), max(ys)) * 1.1
        axes[0].plot([0, mmax], [0, mmax], "r--", lw=1.0, label="y = x reference")
        axes[0].set_xlabel("Mean Predicted SD σ (months)"); axes[0].set_ylabel("Mean Observed |Error| (months)")
        axes[0].legend(); axes[0].grid(alpha=0.25); axes[0].set_title("(a) Dispersion vs Error Bins")
    else:
        axes[0].text(0.5, 0.5, "Scalar model — no dispersion bins", ha="center", va="center"); axes[0].axis("off")

    if lvls:
        ex = [r["expected_pct"] for r in lvls]
        ob = [r["observed_pct"] for r in lvls]
        axes[1].plot(ex, ob, "s-", color="#059669", lw=1.8, label=f"Observed Coverage (MCE={ic.get('mean_calibration_error', 0):.3f})")
        axes[1].plot([0, 100], [0, 100], "r--", lw=1.0, label="Ideal Calibration")
        axes[1].set_xlim(40, 100); axes[1].set_ylim(0, 102)
        axes[1].set_xlabel("Nominal Coverage (%)"); axes[1].set_ylabel("Observed Coverage (%)")
        axes[1].legend(); axes[1].grid(alpha=0.25); axes[1].set_title("(b) Central Interval Calibration")
    else:
        axes[1].text(0.5, 0.5, "Pending PMF interval coverage", ha="center", va="center"); axes[1].axis("off")

    fig.suptitle(f"Uncertainty Calibration — {run_id} ({split}) [{split_proto}]", fontsize=9, fontweight="bold")
    targets = [
        vis_dir / "calibration_plots" / "uncertainty_calibration.png",
        vis_dir / "uncertainty_calibration.png",
        paper_fig_dir / "fig8_uncertainty_calibration.png",
    ]
    if eval_dir is not None:
        targets.extend([
            eval_dir / "reliability_diagram.png",
            eval_dir / "uncertainty_figures" / "reliability_diagram.png",
        ])
    save_dual(fig, targets)

    # Variance histogram + Variance vs |Error| scatter when predictions exist
    if preds_df is not None and not preds_df.empty and "variance" in preds_df.columns and (preds_df["variance"] > 0).any():
        v = preds_df["variance"].to_numpy(float)
        ae = np.abs(preds_df["pred"] - preds_df["true"]).to_numpy(float)
        fig_u, ax_u = plt.subplots(1, 2, figsize=(7.16, 2.7))
        ax_u[0].hist(v, bins=30, color="#6366f1", edgecolor="white", alpha=0.85)
        ax_u[0].set_xlabel("Predictive Variance σ² (mo²)"); ax_u[0].set_ylabel("Count")
        ax_u[0].set_title("(a) Predictive Variance Histogram"); ax_u[0].grid(alpha=0.25)

        ax_u[1].scatter(v, ae, s=9, alpha=0.45, color="#0ea5e9")
        r_var = cal.get("pearson_var_vs_abs_err")
        ax_u[1].set_xlabel("Predictive Variance σ² (mo²)"); ax_u[1].set_ylabel("|Prediction Error| (months)")
        ax_u[1].set_title(f"(b) Variance vs |Error| (r={r_var:.3f})" if r_var is not None else "(b) Variance vs |Error|")
        ax_u[1].grid(alpha=0.25)
        fig_u.suptitle(f"Uncertainty Spread Analysis — {run_id} ({split})", fontsize=9, fontweight="bold")
        u_targets = [vis_dir / "calibration_plots" / "variance_vs_abs_error.png"]
        if eval_dir is not None:
            u_targets.append(eval_dir / "uncertainty_figures" / "variance_vs_abs_error.png")
        save_dual(fig_u, u_targets, also_pdf=False)


def plot_ablation_and_subgroups_and_baselines(ablation_res: dict, metrics_rep: dict, split: str, split_proto: str, vis_dir: Path, paper_fig_dir: Path):
    # Ablation comparison
    ab_items = [(k, v) for k, v in ablation_res.get("ablation", {}).items() if v is not None]
    if ab_items:
        fig_ab, ax_ab = plt.subplots(figsize=(6.4, 3.0))
        labels = [k for k, _ in ab_items]
        maes = [v["mae"] for _, v in ab_items]
        errs_lo = [max(0.0, v["mae"] - v["ci95"][0]) if v.get("ci95") else 0.0 for _, v in ab_items]
        errs_hi = [max(0.0, v["ci95"][1] - v["mae"]) if v.get("ci95") else 0.0 for _, v in ab_items]
        cols = ["#1d4ed8" if "Full" in l else "#64748b" for l in labels]
        bars = ax_ab.bar(range(len(labels)), maes, yerr=[errs_lo, errs_hi], capsize=3, color=cols, alpha=0.88)
        for i, b in enumerate(bars):
            ax_ab.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{maes[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax_ab.set_xticks(range(len(labels))); ax_ab.set_xticklabels(labels, rotation=20, ha="right")
        ax_ab.set_ylabel("MAE (months, 95% CI)"); ax_ab.set_ylim(0, max(maes) + 1.5)
        ax_ab.set_title(f"Table V Ablation Study ({split} split) [{split_proto}]", fontsize=9, fontweight="bold")
        ax_ab.grid(axis="y", alpha=0.25)
        save_dual(fig_ab, [vis_dir / "ablation_comparison.png", paper_fig_dir / "fig9_ablation_comparison.png"])

    # Subgroup analysis
    st = metrics_rep.get("stratified", {})
    sub_order = [
        ("male", "Male"),
        ("female", "Female"),
        ("younger_female", "Female ≤11y"),
        ("older_female", "Female >11y"),
        ("younger_male", "Male ≤13y"),
        ("older_male", "Male >13y"),
    ]
    sub_rows = [(lbl, st[k]) for k, lbl in sub_order if k in st and st[k].get("n", 0) > 0]
    if sub_rows:
        fig_sg, ax_sg = plt.subplots(figsize=(6.4, 2.9))
        xi = np.arange(len(sub_rows))
        maes = [v["mae"] for _, v in sub_rows]
        rmses = [v["rmse"] for _, v in sub_rows]
        ax_sg.bar(xi - 0.18, maes, width=0.35, label="MAE (mo.)", color="#2563eb")
        ax_sg.bar(xi + 0.18, rmses, width=0.35, label="RMSE (mo.)", color="#93c5fd")
        for i in range(len(sub_rows)):
            ax_sg.text(xi[i] - 0.18, maes[i] + 0.1, f"{maes[i]:.2f}", ha="center", fontsize=6.8)
            ax_sg.text(xi[i] + 0.18, rmses[i] + 0.1, f"{rmses[i]:.2f}", ha="center", fontsize=6.8)
        ax_sg.set_xticks(xi); ax_sg.set_xticklabels([f"{lbl}\n(n={v['n']})" for lbl, v in sub_rows])
        ax_sg.set_ylabel("Error (months)"); ax_sg.set_ylim(0, max(rmses) + 1.8)
        ax_sg.legend(); ax_sg.grid(axis="y", alpha=0.25)
        ax_sg.set_title(f"Sex & Pubertal Age-Band Subgroup Performance ({split}) [{split_proto}]", fontsize=9, fontweight="bold")
        save_dual(fig_sg, [vis_dir / "subgroup_analysis.png", paper_fig_dir / "fig10_subgroup_analysis.png"])
