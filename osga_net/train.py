"""Train OSGA-Net / baselines / ablations. Checkpoint+resume safe (Kaggle/Colab session limits).

  python train.py --splits data/splits.csv --out runs/osga --model osga
  python train.py --splits data/splits.csv --out runs/osga --resume          # continue after a timeout
"""
import argparse, json, math, os, random, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from osga.dataset import BoneAgeDataset
from osga.model import build_model
from osga.losses import total_loss
from osga.engine import to_device, forward, predict_loader, ModelEMA
from osga.landmarks import evaluate_landmarks
from osga import metrics


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", help="optional JSON config file under configs/ providing experiment defaults")
    p.add_argument("--splits", required=True); p.add_argument("--out", required=True)
    p.add_argument("--model", default="osga",
                   choices=["osga", "resnet18", "resnet50", "effnet_concat", "effnet_xattn", "attn_cnn", "transformer"])
    p.add_argument("--variant", choices=["full", "osga_full", "no_gat", "no_film", "no_ordinal", "no_landmark"],
                   help="shorthand to select one Table V ablation configuration")
    p.add_argument("--heat_mode", default="standard", choices=["standard", "multiscale"],
                   help="landmark heatmap detector architecture (standard=legacy head, multiscale=FPN+CoordConv)")
    p.add_argument("--landmark_scheme", default="legacy13", choices=["legacy13", "rus13"],
                   help="13-node anatomical specification (legacy13 or rus13 Tanner-Whitehouse RUS regions)")
    p.add_argument("--stage", default="both", choices=["both", "1", "2"],
                   help="both (default Stage1->Stage2), 1 (Stage 1 only), or 2 (Stage 2 only)")
    p.add_argument("--no_gat", action="store_true"); p.add_argument("--no_film", action="store_true")
    p.add_argument("--no_ordinal", action="store_true"); p.add_argument("--no_landmark", action="store_true")
    p.add_argument("--detach_roi_coords", action=argparse.BooleanOptionalAction, default=True,
                   help="detach RoI box coords before roi_align (pass --no-detach_roi_coords to ablate)")
    p.add_argument("--detach_soft_heatmap", action=argparse.BooleanOptionalAction, default=None,
                   help="detach heatmap attention in soft_heatmap pooling (default: follows --detach_roi_coords)")
    p.add_argument("--use_chron", action="store_true", help="feed chronological age to FiLM (needs chron_months column)")
    p.add_argument("--landmark_source", default="template", choices=["template", "csv", "none"])
    p.add_argument("--landmark_csv")
    p.add_argument("--normalize_orientation", action="store_true", help="apply discrete 90/180 orientation alignment in preprocessing")
    p.add_argument("--trim_border", action="store_true", help="trim redundant dark background margins before square padding")
    p.add_argument("--roi_csv", help="optional Escobar-17 ROI/orientation CSV (data/escobar_roi_train.csv)")
    p.add_argument("--use_escobar_crop", action="store_true", help="crop hand tightly using Escobar-17 bounding box from --roi_csv")
    p.add_argument("--use_upright_align", action="store_true", help="continuous upright rotation aligning anchor_1 -> f3_0 vertical")
    p.add_argument("--contrast_mode", default="clahe", choices=["clahe", "grayscale", "percentile_clahe", "gamma_clahe", "multi_window3"])
    p.add_argument("--backbone_name", default="effnetv2_s", choices=["effnetv2_s", "effnetv2_m", "convnext_small", "convnext_base"])
    p.add_argument("--use_sex_residual_head", action="store_true", help="add zero-init sex-conditioned residual correction head")
    p.add_argument("--aug_mode", default="standard", choices=["standard", "strong"])
    p.add_argument("--use_global_branch", action="store_true", help="E6: fuse global GAP/GeM backbone vector with local GAT readout")
    p.add_argument("--global_pool", default="gem", choices=["gem", "gap"])
    p.add_argument("--pool_source", default="c5", choices=["c5", "c4"], help="E7: feature stride for regional pooling (c5=32, c4=16)")
    p.add_argument("--pool_mode", default="roi_align", choices=["roi_align", "soft_heatmap"], help="E7: roi_align or soft heatmap attention pooling")
    p.add_argument("--roi_frac", type=float, default=0.17, help="half-box fraction for RoIAlign (use ~0.09 with stride-16 c4)")
    p.add_argument("--late_sex_embed", action="store_true", help="append dedicated late sex embedding before ordinal head")
    p.add_argument("--learnable_adj_alpha", type=float, default=0.0, help="bounded residual adjacency weight added to fixed anatomical prior")
    p.add_argument("--drop_path_rate", type=float, default=0.0, help="linearly scaled StochasticDepth rate across EfficientNetV2-S")
    p.add_argument("--ema_decay", type=float, default=0.0, help="if >0 (e.g. 0.995 or 0.999), track ModelEMA shadow weights")
    p.add_argument("--warmup_epochs", type=int, default=1, help="linear LR warmup epochs in Stage 2 (e.g. 2-3)")
    p.add_argument("--freeze_s1_epochs", type=int, default=0, help="freeze backbone + heat_head for first N Stage-2 epochs to prevent catastrophic landmark forgetting")
    p.add_argument("--freeze_mode", default="both", choices=["both", "heat_only"], help="both: freeze backbone+heat_head; heat_only: freeze only heat_head")
    p.add_argument("--heat_lr_mult", type=float, default=1.0, help="LR multiplier for pretrained heat_head during Stage 2 (e.g. 0.1)")
    p.add_argument("--heat_loss_norm", default="mean", choices=["mean", "mean_all", "sum_hw", "sum_hw_ref48"], help="heatmap MSE pixel/channel reduction")
    p.add_argument("--log_grad_every", type=int, default=0, help="if >0, log per-component KL vs heatmap gradient norms to gradient_component_log.csv every N batches")
    p.add_argument("--abort_if_pck_below", type=float, default=0.0, help="safety stop: abort Stage 2 if val_landmark_pck05 drops below this %")
    p.add_argument("--age_loss_weight", type=float, default=0.0, help="E4: weight on direct SmoothL1/L1 expected-age loss (years scale)")
    p.add_argument("--age_loss_type", default="smooth_l1", choices=["smooth_l1", "l1"])
    p.add_argument("--smooth_l1_beta", type=float, default=2.0)
    p.add_argument("--emd_loss_weight", type=float, default=0.0, help="weight on squared EMD / Cramer ordinal CDF loss")
    p.add_argument("--adaptive_sigma", action="store_true", help="use age-adaptive Gaussian soft labels (narrower for infants)")
    p.add_argument("--sigma_min", type=float, default=2.5)
    p.add_argument("--sigma_max", type=float, default=6.0)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--fold", type=int, default=-1, help=">=0: 5-fold CV on the train split; that fold is the val set")
    p.add_argument("--img_size", type=int, default=384); p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--accum_steps", type=int, default=1, help="gradient accumulation steps (effective batch = batch_size * accum_steps)")
    p.add_argument("--epochs1", type=int, default=20); p.add_argument("--epochs2", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--backbone_lr_mult", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--kl_weight", type=float, default=1.0, help="weight on KL/main bone-age objective in Stage 2")
    p.add_argument("--lam", type=float, default=0.3, help="weight on auxiliary heatmap MSE loss")
    p.add_argument("--coord_loss_weight", type=float, default=0.0, help="weight on masked coordinate Smooth-L1 loss")
    p.add_argument("--sigma", type=float, default=6.0); p.add_argument("--patience", type=int, default=10)
    p.add_argument("--workers", type=int, default=2); p.add_argument("--amp", action="store_true")
    p.add_argument("--log_every", type=int, default=0, help="print intra-epoch loss every N batches (0 = off)")
    p.add_argument("--no_pretrained", action="store_true"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_samples", type=int, default=0, help="debug: cap samples per split")
    p.add_argument("--init_ckpt", help="optional checkpoint weights to initialize from (e.g. stage1_best.pt or progressive resize)")
    p.add_argument("--resume", action="store_true")
    pre_args, _ = p.parse_known_args(argv)
    if pre_args.config and os.path.isfile(pre_args.config):
        cfg_defaults = json.load(open(pre_args.config))
        valid_keys = {act.dest for act in p._actions}
        p.set_defaults(**{k: v for k, v in cfg_defaults.items() if k in valid_keys})
    a = p.parse_args(argv)
    if a.variant:
        a.no_gat = a.no_gat or a.variant == "no_gat"
        a.no_film = a.no_film or a.variant == "no_film"
        a.no_ordinal = a.no_ordinal or a.variant == "no_ordinal"
        a.no_landmark = a.no_landmark or a.variant == "no_landmark"
    if a.stage == "1":
        a.epochs2 = 0
    elif a.stage == "2":
        a.epochs1 = 0
    return a


def cosine(base, t, T, warm=0):
    if t < warm:
        return base * (t + 1) / (warm + 1)
    return base * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, T - warm)))


def _split_protocol(df: pd.DataFrame) -> str:
    if int((df.split == "train").sum()) == 12611 and int((df.split == "val").sum()) == 1425 and int((df.split == "test").sum()) == 200:
        return "official RSNA split (Table II)"
    return "development split - not comparable to Table II"


def make_loaders(a):
    df = pd.read_csv(a.splits)
    proto = _split_protocol(df)
    if a.fold >= 0:
        trn = df[(df.split == "train") & (df.fold != a.fold)]
        val = df[(df.split == "train") & (df.fold == a.fold)]
    else:
        trn, val = df[df.split == "train"], df[df.split == "val"]
    if a.max_samples:
        trn, val = trn.head(a.max_samples), val.head(a.max_samples)
    src = "none" if (a.model != "osga" or a.no_landmark) else a.landmark_source
    kw = dict(img_size=a.img_size, landmark_source=src, landmark_csv=a.landmark_csv,
              normalize_orientation=a.normalize_orientation, trim_border=a.trim_border,
              landmark_scheme=a.landmark_scheme, roi_csv=a.roi_csv,
              use_escobar_crop=a.use_escobar_crop, use_upright_align=a.use_upright_align,
              contrast_mode=a.contrast_mode)
    val_workers = 0 if os.name == "nt" else min(2, a.workers)
    tl = DataLoader(BoneAgeDataset(trn, train=True, aug_mode=a.aug_mode, **kw), a.batch_size, shuffle=True, num_workers=a.workers,
                    drop_last=len(trn) > a.batch_size, pin_memory=True, persistent_workers=a.workers > 0)
    vl = DataLoader(BoneAgeDataset(val, train=False, aug_mode="standard", **kw), a.batch_size, shuffle=False, num_workers=val_workers,
                    pin_memory=True)
    return tl, vl, src, proto, {"train": int(len(trn)), "val": int(len(val))}


@torch.no_grad()
def eval_val_loss(model, vl, dev, amp, lam, sigma, stage, kl_weight=1.0, coord_weight=0.0,
                  age_loss_weight=0.0, age_loss_type="smooth_l1", smooth_l1_beta=2.0,
                  heat_loss_norm="mean", emd_weight=0.0, adaptive_sigma=False,
                  sigma_min=2.5, sigma_max=6.0, src="template", img_size=384, scheme="legacy13"):
    model.eval()
    run_loss, run_heat, run_main, run_age, run_coord, run_emd, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    pred_coords, gt_coords, gt_valids = [], [], []
    for b in vl:
        b = to_device(b, dev)
        with torch.autocast(device_type=dev.type, enabled=amp and dev.type == "cuda"):
            o = forward(model, b)
            loss, parts = total_loss(
                o, b, model, lam, sigma, stage,
                kl_weight=kl_weight, coord_weight=coord_weight,
                age_loss_weight=age_loss_weight, age_loss_type=age_loss_type,
                smooth_l1_beta=smooth_l1_beta, heat_loss_norm=heat_loss_norm,
                emd_weight=emd_weight, adaptive_sigma=adaptive_sigma,
                sigma_min=sigma_min, sigma_max=sigma_max,
            )
        bs = len(b["id"])
        run_loss += float(loss.item()) * bs
        run_heat += float(parts.get("heat", 0.0)) * bs
        run_main += float(parts.get("main", 0.0)) * bs
        run_age += float(parts.get("age", 0.0)) * bs
        run_coord += float(parts.get("coord", 0.0)) * bs
        run_emd += float(parts.get("emd", 0.0)) * bs
        if src == "csv" and o.get("coords") is not None and "lm_coords" in b:
            pred_coords.append(o["coords"].detach().cpu().numpy())
            gt_coords.append(b["lm_coords"].detach().cpu().numpy())
            gt_valids.append(b["heat_valid"].detach().cpu().numpy())
        n += bs
    out = {
        "val_loss": run_loss / max(1, n),
        "val_heatmap_mse": run_heat / max(1, n),
        "val_kl_loss": run_main / max(1, n),
        "val_age_loss": run_age / max(1, n),
        "val_coord_loss": run_coord / max(1, n),
        "val_emd_loss": run_emd / max(1, n),
    }
    if src == "csv" and pred_coords:
        lm_rep = evaluate_landmarks(
            np.concatenate(pred_coords, axis=0),
            np.concatenate(gt_coords, axis=0),
            np.concatenate(gt_valids, axis=0),
            supervision_source="csv",
            image_size=img_size,
            scheme=scheme,
        )
        if lm_rep.get("anatomical_accuracy_established"):
            out["val_landmark_mre_px"] = lm_rep["mean_radial_error_px"]
            out["val_landmark_pck05"] = lm_rep["pck"].get("pck_0.05")
    return out


def _write_stage_artifacts(out_dir: str, history: list[dict], best_stage1_mse: float, best_mae: float):
    s1 = [h for h in history if h.get("stage") == 1]
    s2 = [h for h in history if h.get("stage") == 2]
    if s1:
        pd.DataFrame(s1).to_csv(os.path.join(out_dir, "stage1_training_history.csv"), index=False)
        metrics.save_json({
            "stage": 1,
            "epochs_completed": len(s1),
            "best_val_heatmap_mse": None if best_stage1_mse == float("inf") else round(float(best_stage1_mse), 6),
            "last_epoch": s1[-1],
        }, os.path.join(out_dir, "stage1_metrics.json"))
    if s2:
        pd.DataFrame(s2).to_csv(os.path.join(out_dir, "stage2_training_history.csv"), index=False)
        metrics.save_json({
            "stage": 2,
            "epochs_completed": len(s2),
            "best_val_mae": None if best_mae == float("inf") else round(float(best_mae), 4),
            "last_epoch": s2[-1],
        }, os.path.join(out_dir, "stage2_metrics.json"))


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "train.log")

    def log_line(msg: str):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")
            lf.flush()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = True
    tl, vl, src, proto, split_counts = make_loaders(a)
    mkw = dict(pretrained=not a.no_pretrained)
    if a.model == "osga":
        mkw.update(use_landmark=not a.no_landmark, use_film=not a.no_film, use_gat=not a.no_gat,
                   ordinal=not a.no_ordinal, use_chron=a.use_chron, detach_roi_coords=a.detach_roi_coords,
                   detach_soft_heatmap=a.detach_soft_heatmap,
                   heat_mode=a.heat_mode, landmark_scheme=a.landmark_scheme,
                   roi_frac=a.roi_frac, dropout=a.dropout,
                   use_global_branch=a.use_global_branch, global_pool=a.global_pool,
                   pool_source=a.pool_source, pool_mode=a.pool_mode,
                   late_sex_embed=a.late_sex_embed, learnable_adj_alpha=a.learnable_adj_alpha,
                   drop_path_rate=a.drop_path_rate,
                   backbone_name=a.backbone_name,
                   use_sex_residual_head=a.use_sex_residual_head)
    preprocess_cfg = {
        "normalize_orientation": bool(a.normalize_orientation),
        "trim_border": bool(a.trim_border),
        "roi_csv": a.roi_csv,
        "use_escobar_crop": bool(a.use_escobar_crop),
        "use_upright_align": bool(a.use_upright_align),
        "contrast_mode": a.contrast_mode,
        "landmark_scheme": a.landmark_scheme,
    }
    model = build_model(a.model, **mkw).to(dev)
    ema = ModelEMA(model, decay=a.ema_decay) if (a.ema_decay and a.ema_decay > 0.0) else None
    has_lm = a.model == "osga" and not a.no_landmark and src != "none"
    e1 = a.epochs1 if has_lm else 0
    E = e1 + a.epochs2
    bb_params = list(model.backbone_params())
    heat_params = list(model.heat_head.parameters()) if (has_lm and hasattr(model, "heat_head")) else []
    special_ids = {id(p) for p in bb_params} | {id(p) for p in heat_params}
    rest_params = [p for p in model.parameters() if id(p) not in special_ids]
    groups = [
        {"params": bb_params, "base_lr": a.lr * a.backbone_lr_mult, "name": "backbone"},
        {"params": rest_params, "base_lr": a.lr, "name": "head"},
    ]
    if heat_params:
        groups.append({"params": heat_params, "base_lr": a.lr * a.heat_lr_mult, "name": "heat_head"})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and dev.type == "cuda")
    st = {
        "epoch": 0, "best_mae": float("inf"), "best_s1_mse": float("inf"),
        "best_lm_mre": float("inf"), "best_lm_pck": -1.0, "best_joint_score": float("inf"),
        "bad": 0, "history": [],
    }
    last = os.path.join(a.out, "last.pt")
    best = os.path.join(a.out, "best.pt")
    s1_best = os.path.join(a.out, "stage1_best.pt")
    s1_last = os.path.join(a.out, "stage1_last.pt")
    s2_best = os.path.join(a.out, "stage2_best.pt")
    s2_last = os.path.join(a.out, "stage2_last.pt")
    best_lm_ckpt = os.path.join(a.out, "best_landmark.pt")
    best_ba_ckpt = os.path.join(a.out, "best_boneage.pt")
    best_jt_ckpt = os.path.join(a.out, "best_joint.pt")
    grad_log_csv = os.path.join(a.out, "gradient_component_log.csv")

    def _gnorm(gs):
        sq = sum(float(g.detach().float().pow(2).sum().item()) for g in gs if g is not None)
        return math.sqrt(sq)

    def _gcos(ga, gb):
        dot = sum(float((x.detach().float() * y.detach().float()).sum().item()) for x, y in zip(ga, gb) if x is not None and y is not None)
        na, nb = _gnorm(ga), _gnorm(gb)
        return (dot / (na * nb)) if (na > 0 and nb > 0) else None

    def _log_batch_grads(ep_num: int, stg_num: int, step_num: int, out_d: dict, batch_d: dict, parts_d: dict, loss_t):
        from osga.losses import soft_labels, heatmap_loss
        if stg_num != 2 or "logits" not in out_d or out_d.get("heat") is None:
            return
        all_p = [p for p in model.parameters() if p.requires_grad]
        pmap = {id(p): idx for idx, p in enumerate(all_p)}
        sl_t = soft_labels(batch_d["age"], model.bins, a.sigma)
        l_k = torch.nn.functional.kl_div(torch.nn.functional.log_softmax(out_d["logits"].float(), -1), sl_t, reduction="batchmean")
        l_h = heatmap_loss(out_d["heat"], batch_d["heat"], batch_d["heat_valid"], norm=a.heat_loss_norm)
        gk = torch.autograd.grad(l_k, all_p, retain_graph=True, allow_unused=True) if l_k.requires_grad else [None] * len(all_p)
        gh = torch.autograd.grad(l_h, all_p, retain_graph=True, allow_unused=True) if l_h.requires_grad else [None] * len(all_p)
        def _sel(mod):
            ps = [p for p in mod.parameters() if id(p) in pmap]
            return [gk[pmap[id(p)]] for p in ps], [gh[pmap[id(p)]] for p in ps]
        bb_k, bb_h = _sel(model.backbone)
        hh_k, hh_h = _sel(model.heat_head) if hasattr(model, "heat_head") else ([], [])
        ce_k, ce_h = _sel(model.coord_embed) if hasattr(model, "coord_embed") else ([], [])
        gt_k, gt_h = (_sel(model.gat1)[0] + _sel(model.gat2)[0], _sel(model.gat1)[1] + _sel(model.gat2)[1]) if hasattr(model, "gat1") else ([], [])
        cos_bb = _gcos(bb_k, bb_h)
        row_g = {
            "epoch": ep_num, "stage": stg_num, "step": step_num,
            "raw_kl": round(float(l_k.item()), 6),
            "raw_hm": round(float(l_h.item()), 8),
            "raw_coord": round(float(parts_d.get("coord", 0.0)), 6),
            "weighted_kl": round(a.kl_weight * float(l_k.item()), 6),
            "weighted_hm": round(a.lam * float(l_h.item()), 6),
            "weighted_coord": round(a.coord_loss_weight * float(parts_d.get("coord", 0.0)), 6),
            "combined_loss": round(float(loss_t.item()), 6),
            "bb_kl_norm": round(_gnorm(bb_k), 6),
            "bb_hm_norm": round(_gnorm(bb_h), 6),
            "heat_kl_norm": round(_gnorm(hh_k), 6),
            "heat_hm_norm": round(_gnorm(hh_h), 6),
            "coord_embed_kl_norm": round(_gnorm(ce_k), 6),
            "coord_embed_hm_norm": round(_gnorm(ce_h), 6),
            "gat_kl_norm": round(_gnorm(gt_k), 6),
            "gat_hm_norm": round(_gnorm(gt_h), 6),
            "bb_cos_kl_vs_hm": round(cos_bb, 5) if cos_bb is not None else "",
        }
        write_hdr = not os.path.exists(grad_log_csv)
        pd.DataFrame([row_g]).to_csv(grad_log_csv, mode="a", header=write_hdr, index=False)

    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt"):
            opt.load_state_dict(ck["opt"])
            for g in opt.param_groups:
                if g.get("name") == "backbone":
                    g["base_lr"] = a.lr * a.backbone_lr_mult
                elif g.get("name") == "heat_head":
                    g["base_lr"] = a.lr * a.heat_lr_mult
                else:
                    g["base_lr"] = a.lr
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema"):
            ema.ema.load_state_dict(ck["ema"])
        st = ck["state"]
        st.setdefault("best_s1_mse", float("inf"))
        print(f"resumed at epoch {st['epoch']}/{E}")
    elif a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        model_sd = model.state_dict()
        loaded = {k: v for k, v in ck["model"].items() if k in model_sd and model_sd[k].shape == v.shape}
        model_sd.update(loaded)
        model.load_state_dict(model_sd)
        if ema is not None:
            ema.ema.load_state_dict(model.state_dict())
        print(f"initialized {len(loaded)}/{len(model_sd)} matching tensors from {a.init_ckpt}")

    args_payload = {**vars(a), "landmark_source_effective": src, "split_protocol": proto}
    json.dump(args_payload, open(os.path.join(a.out, "args.json"), "w"), indent=2)
    json.dump({
        "model": a.model,
        "variant": a.variant or ("full" if a.model == "osga" else a.model),
        "backbone": "EfficientNetV2-S" if a.model != "resnet18" else ("ResNet-50" if a.model == "resnet50" else "ResNet-18"),
        "img_size": a.img_size,
        "batch_size": a.batch_size,
        "accum_steps": a.accum_steps,
        "effective_batch_size": int(a.batch_size) * max(1, int(a.accum_steps)),
        "optimizer": "AdamW",
        "lr_schedule": "cosine",
        "lr": a.lr,
        "backbone_lr_mult": a.backbone_lr_mult,
        "weight_decay": a.weight_decay,
        "epochs1": e1,
        "epochs2": a.epochs2,
        "gat_layers": 2 if (a.model == "osga" and not a.no_gat) else 0,
        "gat_heads": 4 if (a.model == "osga" and not a.no_gat) else 0,
        "num_bins": 228 if (a.model == "osga" and not a.no_ordinal) or a.model == "attn_cnn" else 1,
        "heat_mode": a.heat_mode if (a.model == "osga" and not a.no_landmark) else None,
        "landmark_scheme": a.landmark_scheme if a.model == "osga" else None,
        "kl_loss_weight": a.kl_weight,
        "age_loss_weight": a.age_loss_weight,
        "age_loss_type": a.age_loss_type,
        "smooth_l1_beta": a.smooth_l1_beta,
        "heatmap_loss_weight": a.lam if has_lm else 0.0,
        "coord_loss_weight": a.coord_loss_weight if has_lm else 0.0,
        "sigma": a.sigma,
        "ema_decay": a.ema_decay,
        "warmup_epochs": a.warmup_epochs,
        "freeze_s1_epochs": a.freeze_s1_epochs,
        "freeze_mode": a.freeze_mode,
        "heat_lr_mult": a.heat_lr_mult,
        "heat_loss_norm": a.heat_loss_norm,
        "joint_criterion": "val_mae + 0.5*max(0, mre-3.0) + 0.5*max(0, 99.0-pck05)",
        "aug_mode": a.aug_mode,
        "preprocess_cfg": preprocess_cfg,
        "model_kwargs": {**mkw, "pretrained": False},
        "patience": a.patience,
        "amp": bool(a.amp),
        "seed": a.seed,
        "landmark_source": src,
        "split_protocol": proto,
        "split_counts": split_counts,
        "heatmap_resolution": f"13x{a.img_size // 8}x{a.img_size // 8}" if has_lm else None,
    }, open(os.path.join(a.out, "config.json"), "w"), indent=2)

    for ep in range(st["epoch"], E):
        stage = 1 if ep < e1 else 2
        t0 = time.time(); model.train()
        T, t = (e1, ep) if stage == 1 else (a.epochs2, ep - e1)
        freeze_now = (stage == 2 and t < int(a.freeze_s1_epochs))
        freeze_bb = freeze_now and (a.freeze_mode == "both")
        for p in bb_params:
            p.requires_grad_(not freeze_bb)
        for p in heat_params:
            p.requires_grad_(not freeze_now)
        for g in opt.param_groups:
            if freeze_bb and g.get("name") == "backbone":
                g["lr"] = 0.0
            elif freeze_now and g.get("name") == "heat_head":
                g["lr"] = 0.0
            else:
                g["lr"] = cosine(g["base_lr"], t, T, warm=a.warmup_epochs if stage == 2 else 0)
        if stage == 2 and freeze_bb:
            model.backbone.eval()
        if stage == 2 and freeze_now and hasattr(model, "heat_head"):
            model.heat_head.eval()
        run, run_h, run_m, run_ag, run_ae, n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        acc = max(1, a.accum_steps)
        num_batches = len(tl)
        opt.zero_grad(set_to_none=True)
        for step, b in enumerate(tl, 1):
            b = to_device(b, dev)
            with torch.autocast(device_type=dev.type, enabled=a.amp and dev.type == "cuda"):
                out = forward(model, b)
                loss, parts = total_loss(
                    out, b, model, a.lam, a.sigma, stage,
                    kl_weight=a.kl_weight, coord_weight=a.coord_loss_weight,
                    age_loss_weight=a.age_loss_weight, age_loss_type=a.age_loss_type,
                    smooth_l1_beta=a.smooth_l1_beta, heat_loss_norm=a.heat_loss_norm,
                    emd_weight=a.emd_loss_weight, adaptive_sigma=a.adaptive_sigma,
                    sigma_min=a.sigma_min, sigma_max=a.sigma_max,
                )
            if a.log_grad_every > 0 and (step == 1 or step % a.log_grad_every == 0):
                _log_batch_grads(ep + 1, stage, step, out, b, parts, loss)
            win_start = ((step - 1) // acc) * acc
            win_len = min(acc, num_batches - win_start)
            scaler.scale(loss / win_len).backward()
            if (step % acc == 0) or (step == num_batches):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
            bs = len(b["id"])
            run += float(loss.item()) * bs
            run_h += float(parts.get("heat", 0.0)) * bs
            run_m += float(parts.get("main", 0.0)) * bs
            run_ag += float(parts.get("age", 0.0)) * bs
            if stage == 2 and "pred" in out:
                run_ae += float((out["pred"].detach() - b["age"]).abs().sum().item())
            n += bs
            if a.log_every and (step % a.log_every == 0 or step == num_batches):
                log_line(f"[ep {ep + 1} stg {stage}] step {step}/{num_batches} avg_loss={run / max(1, n):.4f}")

        rec = {
            "epoch": ep + 1,
            "stage": stage,
            "train_loss": run / max(1, n),
            "heatmap_mse": run_h / max(1, n),
            "kl_loss": run_m / max(1, n) if stage == 2 else 0.0,
            "age_loss": run_ag / max(1, n) if stage == 2 else 0.0,
            "lr": float(opt.param_groups[1]["lr"]),
        }
        if stage == 2:
            rec["train_mae"] = run_ae / max(1, n)

        eval_model = ema.ema if (ema is not None and stage == 2) else model
        v_losses = eval_val_loss(
            eval_model, vl, dev, a.amp, a.lam, a.sigma, stage,
            kl_weight=a.kl_weight, coord_weight=a.coord_loss_weight,
            age_loss_weight=a.age_loss_weight, age_loss_type=a.age_loss_type,
            smooth_l1_beta=a.smooth_l1_beta, heat_loss_norm=a.heat_loss_norm,
            emd_weight=a.emd_loss_weight, adaptive_sigma=a.adaptive_sigma,
            sigma_min=a.sigma_min, sigma_max=a.sigma_max,
            src=src, img_size=a.img_size, scheme=a.landmark_scheme,
        )
        rec.update({k: round(float(v), 6) for k, v in v_losses.items()})

        # Independent A: best_landmark.pt (lowest val MRE, tie-broken by highest PCK@0.05)
        lm_mre = v_losses.get("val_landmark_mre_px")
        lm_pck = v_losses.get("val_landmark_pck05")
        if lm_mre is not None and lm_pck is not None:
            st.setdefault("best_lm_mre", float("inf"))
            st.setdefault("best_lm_pck", -1.0)
            if (lm_mre < st["best_lm_mre"]) or (lm_mre == st["best_lm_mre"] and lm_pck > st["best_lm_pck"]):
                st["best_lm_mre"] = float(lm_mre)
                st["best_lm_pck"] = float(lm_pck)
                torch.save({
                    "model": eval_model.state_dict(),
                    "opt": opt.state_dict(),
                    "model_name": a.model,
                    "model_kwargs": {**mkw, "pretrained": False},
                    "preprocess_cfg": preprocess_cfg,
                    "img_size": a.img_size,
                    "epoch": ep + 1,
                    "stage": stage,
                    "selection_type": "best_landmark",
                    "val_metrics": dict(rec),
                }, best_lm_ckpt)

        if stage == 1:
            vmse = v_losses["val_heatmap_mse"]
            if vmse < st["best_s1_mse"]:
                st["best_s1_mse"] = vmse
                torch.save({
                    "model": model.state_dict(),
                    "model_name": a.model,
                    "model_kwargs": {**mkw, "pretrained": False},
                    "preprocess_cfg": preprocess_cfg,
                    "img_size": a.img_size,
                    "epoch": ep + 1,
                    "stage": 1,
                    "val_heatmap_mse": vmse,
                    "val_metrics": dict(rec),
                }, s1_best)
            torch.save({
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "ema": ema.ema.state_dict() if ema is not None else None,
                "model_name": a.model,
                "model_kwargs": {**mkw, "pretrained": False},
                "preprocess_cfg": preprocess_cfg,
                "img_size": a.img_size,
                "epoch": ep + 1,
                "stage": 1,
                "state": st,
            }, s1_last)
        else:
            df = predict_loader(eval_model, vl, dev, a.amp)
            m = metrics.basic(df.true, df.pred)
            rec.update(val_mae=m["mae"], val_rmse=m["rmse"], eval_weights="ema" if ema is not None else "raw")
            # Independent B: best_boneage.pt (lowest val MAE)
            if m["mae"] < st["best_mae"]:
                st["best_mae"], st["bad"] = m["mae"], 0
                best_payload = {
                    "model": eval_model.state_dict(),
                    "opt": opt.state_dict(),
                    "model_name": a.model,
                    "model_kwargs": {**mkw, "pretrained": False},
                    "preprocess_cfg": preprocess_cfg,
                    "img_size": a.img_size,
                    "epoch": ep + 1,
                    "stage": 2,
                    "selection_type": "best_boneage",
                    "val_mae": m["mae"],
                    "val_rmse": m["rmse"],
                    "val_metrics": dict(rec),
                    "used_ema": ema is not None,
                }
                torch.save(best_payload, best)
                torch.save(best_payload, s2_best)
                torch.save(best_payload, best_ba_ckpt)
            else:
                st["bad"] += 1

            # Independent C: best_joint.pt (lowest joint score penalizing landmark drift beyond 3.0 px / <99.0% PCK)
            if lm_mre is not None and lm_pck is not None:
                joint_score = float(m["mae"]) + 0.5 * max(0.0, float(lm_mre) - 3.0) + 0.5 * max(0.0, 99.0 - float(lm_pck))
                rec["val_joint_score"] = round(joint_score, 4)
                st.setdefault("best_joint_score", float("inf"))
                if joint_score < st["best_joint_score"]:
                    st["best_joint_score"] = joint_score
                    torch.save({
                        "model": eval_model.state_dict(),
                        "opt": opt.state_dict(),
                        "model_name": a.model,
                        "model_kwargs": {**mkw, "pretrained": False},
                        "preprocess_cfg": preprocess_cfg,
                        "img_size": a.img_size,
                        "epoch": ep + 1,
                        "stage": 2,
                        "selection_type": "best_joint",
                        "joint_criterion": "val_mae + 0.5*max(0, mre-3.0) + 0.5*max(0, 99.0-pck05)",
                        "val_joint_score": joint_score,
                        "val_mae": m["mae"],
                        "val_rmse": m["rmse"],
                        "val_landmark_mre_px": lm_mre,
                        "val_landmark_pck05": lm_pck,
                        "val_metrics": dict(rec),
                        "used_ema": ema is not None,
                    }, best_jt_ckpt)

            if a.abort_if_pck_below > 0 and lm_pck is not None and float(lm_pck) < float(a.abort_if_pck_below):
                rec["sec"] = round(time.time() - t0, 1)
                st["history"].append(rec); st["epoch"] = ep + 1
                log_line(json.dumps(rec))
                log_line(f"SAFETY ABORT: val_landmark_pck05={lm_pck:.2f}% < threshold {a.abort_if_pck_below:.2f}%")
                json.dump(st["history"], open(os.path.join(a.out, "history.json"), "w"), indent=2)
                _write_stage_artifacts(a.out, st["history"], st["best_s1_mse"], st["best_mae"])
                break

        rec["sec"] = round(time.time() - t0, 1)
        st["history"].append(rec); st["epoch"] = ep + 1
        log_line(json.dumps(rec))

        last_payload = {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "ema": ema.ema.state_dict() if ema is not None else None,
            "preprocess_cfg": preprocess_cfg,
            "state": st,
        }
        torch.save(last_payload, last + ".tmp")
        os.replace(last + ".tmp", last)
        if stage == 2:
            torch.save(last_payload, s2_last + ".tmp")
            os.replace(s2_last + ".tmp", s2_last)
        json.dump(st["history"], open(os.path.join(a.out, "history.json"), "w"), indent=2)
        _write_stage_artifacts(a.out, st["history"], st["best_s1_mse"], st["best_mae"])
        if stage == 2 and st["bad"] >= a.patience:
            print("early stopping"); break
    print("best val MAE (months):", st["best_mae"])


if __name__ == "__main__":
    main()
