"""Training manager service for background Stage 1 / Stage 2 OSGA-Net and baseline training."""
from __future__ import annotations
import json
import math
import time
import logging
import threading
from pathlib import Path
from typing import Any, Callable
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..core.config import settings
from osga.dataset import BoneAgeDataset
from osga.model import build_model
from osga.losses import total_loss
from osga.engine import to_device, forward, predict_loader
from osga import metrics

logger = logging.getLogger("training_service")


def cosine_lr(base: float, t: int, T: int, warm: int = 0) -> float:
    if t < warm:
        return base * (t + 1) / (warm + 1)
    return base * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, T - warm)))


def extract_loss_parts(parts: dict[str, float], stage: int) -> tuple[float, float]:
    """Map osga.losses.total_loss parts dict {'heat', ['main']} to (heatmap_mse, kl_loss)."""
    if "heat" not in parts:
        logger.error("Missing 'heat' key in total_loss output: %s", list(parts.keys()))
        raise KeyError("Missing required 'heat' key in total_loss parts")
    heat_mse = float(parts["heat"])
    if stage == 1:
        return heat_mse, 0.0
    if "main" not in parts:
        logger.error("Missing 'main' key in total_loss output for stage %d: %s", stage, list(parts.keys()))
        raise KeyError(f"Missing required 'main' key in total_loss parts for stage {stage}")
    return heat_mse, float(parts["main"])


class TrainingManager:
    _instance: TrainingManager | None = None

    def __init__(self, out_dir: str | Path | None = None):
        self.out_dir = Path(out_dir) if out_dir else Path(settings.RUNS_DIR) / "osga"
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.status = "idle"
        self.current_stage = 0
        self.current_epoch = 0
        self.total_epochs = 0
        self.current_batch = 0
        self.total_batches = 0
        self.best_mae: float = float("inf")
        self.best_s1_mse: float = float("inf")
        self.history: list[dict[str, Any]] = []
        self.logs: list[str] = []
        self.error_message: str | None = None
        self.started_at: float | None = None
        self.active_run_id: str = self.out_dir.name

        self._thread: threading.Thread | None = None
        self._pause_requested = threading.Event()
        self._stop_requested = threading.Event()
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []

        self._load_run_state(self.out_dir)

    def _load_run_state(self, run_dir: Path):
        self.history = []
        self.best_mae = float("inf")
        self.best_s1_mse = float("inf")
        self.current_stage = 0
        self.current_epoch = 0
        self.total_epochs = 0
        self.status = "idle"
        self.active_run_id = run_dir.name

        hist_file = run_dir / "history.json"
        if hist_file.is_file():
            try:
                self.history = json.loads(hist_file.read_text())
                if self.history:
                    maes = [h["val_mae"] for h in self.history if "val_mae" in h]
                    if maes:
                        self.best_mae = min(maes)
                    mses = [h["val_heatmap_mse"] for h in self.history if h.get("stage") == 1 and "val_heatmap_mse" in h]
                    if mses:
                        self.best_s1_mse = min(mses)
                    last_entry = self.history[-1]
                    self.current_stage = int(last_entry.get("stage", 0) or 0)
                    self.current_epoch = int(last_entry.get("epoch", len(self.history)) or len(self.history))
            except Exception:
                pass

        args_file = run_dir / "args.json"
        if self.history and args_file.is_file():
            try:
                args_data = json.loads(args_file.read_text())
                self.total_epochs = int(args_data.get("epochs1", 0) or 0) + int(args_data.get("epochs2", 0) or 0)
            except Exception:
                pass
        if self.history and self.total_epochs <= 0:
            self.total_epochs = self.current_epoch
        if self.history and ((run_dir / "best.pt").is_file() or (run_dir / "stage1_best.pt").is_file()):
            self.status = "completed"

        log_file = run_dir / "train.log"
        if log_file.is_file():
            try:
                lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                self.logs = lines[-200:]
            except Exception:
                self.logs = []

    @classmethod
    def get_instance(cls) -> TrainingManager:
        if cls._instance is None:
            cls._instance = TrainingManager()
        return cls._instance

    def _append_log(self, msg: str):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        self.logs.append(line)
        if len(self.logs) > 500:
            self.logs = self.logs[-500:]
        try:
            with open(self.out_dir / "train.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass
        self.broadcast({"type": "log", "line": line})

    def subscribe(self, callback: Callable[[dict[str, Any]], None]):
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[dict[str, Any]], None]):
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def broadcast(self, message: dict[str, Any]):
        for cb in list(self._subscribers):
            try:
                cb(message)
            except Exception:
                pass

    def get_status(self) -> dict[str, Any]:
        last_metric = self.history[-1] if self.history else {}
        elapsed_sec = round(time.time() - self.started_at, 1) if self.started_at and self.status.startswith("running") else round(sum(float(h.get("sec", h.get("duration_sec", 0)) or 0) for h in self.history), 1)
        return {
            "run_id": self.active_run_id,
            "status": self.status,
            "stage": self.current_stage,
            "epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "batch": self.current_batch,
            "total_batches": self.total_batches,
            "best_mae": self.best_mae if self.best_mae != float("inf") else None,
            "best_stage1_mse": self.best_s1_mse if self.best_s1_mse != float("inf") else None,
            "last_train_loss": last_metric.get("train_loss"),
            "last_val_loss": last_metric.get("val_loss"),
            "last_heatmap_mse": last_metric.get("heatmap_mse"),
            "last_val_heatmap_mse": last_metric.get("val_heatmap_mse"),
            "last_kl_loss": last_metric.get("kl_loss"),
            "last_train_mae": last_metric.get("train_mae"),
            "last_val_mae": last_metric.get("val_mae"),
            "last_val_rmse": last_metric.get("val_rmse"),
            "learning_rate": last_metric.get("lr"),
            "elapsed_sec": elapsed_sec,
            "error_message": self.error_message,
            "completed_epochs": len(self.history),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }

    def get_history(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id:
            p = Path(settings.RUNS_DIR) / run_id / "history.json"
            if p.is_file():
                try:
                    return json.loads(p.read_text())
                except Exception:
                    return []
            return []
        return self.history

    def get_logs(self, run_id: str | None = None, tail: int = 200) -> list[str]:
        if run_id and run_id != self.active_run_id:
            lp = Path(settings.RUNS_DIR) / run_id / "train.log"
            if lp.is_file():
                try:
                    return lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-tail:]
                except Exception:
                    return []
            return []
        return self.logs[-tail:]

    def get_checkpoints(self, include_all_runs: bool = False) -> list[dict[str, Any]]:
        ckpts = []
        runs_root = Path(settings.RUNS_DIR).resolve()
        repo_root = runs_root.parent
        target_dirs = [self.out_dir]
        if include_all_runs and runs_root.is_dir():
            target_dirs = sorted([d for d in runs_root.iterdir() if d.is_dir()], key=lambda x: x.name)
            adv_root = runs_root / "osga_advanced_mae38"
            if adv_root.is_dir():
                target_dirs.extend(sorted([d for d in adv_root.iterdir() if d.is_dir()], key=lambda x: x.name))
        seen = set()
        for rdir in target_dirs:
            for name in ("best.pt", "best_joint.pt", "stage2_best.pt", "stage1_best.pt", "last.pt", "stage1_last.pt", "stage2_last.pt"):
                p = rdir / name
                if not p.is_file() or str(p.resolve()) in seen:
                    continue
                seen.add(str(p.resolve()))
                rel_path = (
                    str(p.resolve().relative_to(repo_root)).replace("\\", "/")
                    if repo_root in p.resolve().parents
                    else str(p).replace("\\", "/")
                )
                info: dict[str, Any] = {
                    "run_id": rdir.name,
                    "name": name,
                    "label": f"{rdir.name}/{name}",
                    "path": rel_path,
                    "rel_path": rel_path,
                    "size_bytes": p.stat().st_size,
                    "last_modified": p.stat().st_mtime,
                }
                try:
                    data = torch.load(str(p), map_location="cpu", weights_only=False)
                    mkw = data.get("model_kwargs") or {}
                    info["epoch"] = data.get("epoch")
                    info["stage"] = data.get("stage")
                    info["val_mae"] = data.get("val_mae")
                    info["val_heatmap_mse"] = data.get("val_heatmap_mse")
                    info["model_name"] = data.get("model_name", "osga")
                    info["img_size"] = data.get("img_size", 384)
                    info["landmark_scheme"] = mkw.get("landmark_scheme", "legacy13")
                    info["heat_mode"] = mkw.get("heat_mode", "standard")
                    info["pool_mode"] = mkw.get("pool_mode", "roi_align")
                    info["use_global_branch"] = bool(mkw.get("use_global_branch", False))
                    info["use_sex_residual_head"] = bool(mkw.get("use_sex_residual_head", False))
                    info["compatible"] = True
                except Exception as exc:
                    info["compatible"] = False
                    info["load_error"] = str(exc)
                ckpts.append(info)
        return ckpts

    def list_experiments(self) -> list[dict[str, Any]]:
        runs_root = Path(settings.RUNS_DIR)
        if not runs_root.is_dir():
            return []
        exps = []
        for d in sorted(runs_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            args = json.loads((d / "args.json").read_text()) if (d / "args.json").is_file() else {}
            cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").is_file() else {}
            hist = json.loads((d / "history.json").read_text()) if (d / "history.json").is_file() else []
            mv = json.loads((d / "metrics_val.json").read_text()) if (d / "metrics_val.json").is_file() else None
            mt = json.loads((d / "metrics_test.json").read_text()) if (d / "metrics_test.json").is_file() else None
            maes = [h["val_mae"] for h in hist if "val_mae" in h]
            dur = sum(float(h.get("sec", h.get("duration_sec", 0)) or 0) for h in hist)
            ckpt_best = d / "best.pt"
            ckpt_last = d / "last.pt"
            ckpt_s1 = d / "stage1_best.pt"
            if self.status.startswith("running") and d.resolve() == self.out_dir.resolve():
                run_status = self.status
            elif ckpt_best.is_file() or ckpt_s1.is_file():
                run_status = "completed"
            elif ckpt_last.is_file():
                run_status = "interrupted"
            else:
                run_status = "pending"
            exps.append({
                "experiment_id": d.name,
                "timestamp": d.stat().st_mtime,
                "model": args.get("model", cfg.get("model", "osga")),
                "variant": args.get("variant", cfg.get("variant", "full")),
                "img_size": args.get("img_size", cfg.get("img_size", 384)),
                "batch_size": args.get("batch_size", cfg.get("batch_size")),
                "accum_steps": args.get("accum_steps", cfg.get("accum_steps", 1)),
                "lr": args.get("lr", cfg.get("lr")),
                "epochs1": args.get("epochs1", cfg.get("epochs1", 0)),
                "epochs2": args.get("epochs2", cfg.get("epochs2", 0)),
                "completed_epochs": len(hist),
                "best_val_mae": round(min(maes), 3) if maes else (round(mv["overall"]["mae"], 3) if mv and mv.get("overall") else None),
                "test_mae": round(mt["overall"]["mae"], 3) if mt and mt.get("overall") else None,
                "test_rmse": round(mt["overall"]["rmse"], 3) if mt and mt.get("overall") else None,
                "duration_sec": round(dur, 1),
                "status": run_status,
                "checkpoint_path": str(ckpt_best if ckpt_best.is_file() else (ckpt_s1 if ckpt_s1.is_file() else ckpt_last)),
                "has_best": ckpt_best.is_file(),
                "has_last": ckpt_last.is_file(),
                "has_stage1": ckpt_s1.is_file(),
                "has_logs": (d / "train.log").is_file(),
                "split_protocol": cfg.get("split_protocol", "development split - not comparable to Table II"),
            })
        return exps

    def start_training(
        self,
        splits_path: str | Path | None = None,
        img_size: int = 384,
        batch_size: int = 32,
        accum_steps: int = 1,
        epochs1: int = 20,
        epochs2: int = 50,
        lr: float = 3e-4,
        backbone_lr_mult: float = 0.1,
        weight_decay: float = 1e-4,
        lam: float = 0.3,
        sigma: float = 6.0,
        patience: int = 10,
        pretrained: bool = True,
        detach_roi_coords: bool = True,
        resume: bool = False,
        model_name: str = "osga",
        variant: str | None = None,
        run_id: str | None = None,
        init_ckpt: str | None = None,
        amp: bool = True,
        max_samples: int = 0,
        heat_mode: str = "standard",
        landmark_scheme: str = "legacy13",
        landmark_source: str = "template",
        landmark_csv: str | None = None,
        kl_weight: float = 1.0,
        coord_loss_weight: float = 0.0,
        normalize_orientation: bool = False,
    ) -> dict[str, Any]:
        if self.status in ("running_stage1", "running_stage2"):
            return {"status": "error", "message": "Training is already in progress"}

        if run_id:
            self.out_dir = Path(settings.RUNS_DIR) / run_id
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._load_run_state(self.out_dir)

        self._pause_requested.clear()
        self._stop_requested.clear()
        self.error_message = None
        self.started_at = time.time()

        splits = Path(splits_path) if splits_path else settings.SPLITS_CSV
        if not splits.is_file():
            splits = Path("data/splits.csv")
        if not splits.is_file():
            return {"status": "error", "message": f"Splits file not found at {splits}"}

        cfg = {
            "splits": str(splits),
            "out": str(self.out_dir),
            "run_id": self.out_dir.name,
            "model": model_name,
            "variant": variant,
            "img_size": img_size,
            "batch_size": batch_size,
            "accum_steps": accum_steps,
            "epochs1": epochs1,
            "epochs2": epochs2,
            "lr": lr,
            "backbone_lr_mult": backbone_lr_mult,
            "weight_decay": weight_decay,
            "lam": lam,
            "sigma": sigma,
            "patience": patience,
            "pretrained": pretrained,
            "detach_roi_coords": detach_roi_coords,
            "resume": resume,
            "init_ckpt": init_ckpt,
            "amp": amp,
            "max_samples": max_samples,
            "heat_mode": heat_mode,
            "landmark_scheme": landmark_scheme,
            "landmark_source": landmark_source,
            "landmark_csv": landmark_csv,
            "kl_weight": kl_weight,
            "coord_loss_weight": coord_loss_weight,
            "normalize_orientation": normalize_orientation,
        }

        self._thread = threading.Thread(target=self._run_training_loop, args=(cfg,), daemon=True)
        self._thread.start()
        return {"status": "started", "config": cfg}

    def pause_training(self) -> dict[str, Any]:
        if self.status not in ("running_stage1", "running_stage2"):
            return {"status": "error", "message": "No active training run to pause"}
        self._pause_requested.set()
        self._append_log("Pause requested by user; finishing current epoch safely.")
        return {"status": "pause_requested"}

    def resume_training(self, run_id: str | None = None) -> dict[str, Any]:
        if run_id:
            self.out_dir = Path(settings.RUNS_DIR) / run_id
        last_ckpt = self.out_dir / "last.pt"
        if not last_ckpt.is_file():
            return {"status": "error", "message": "No checkpoint (last.pt) found to resume from"}
        args_file = self.out_dir / "args.json"
        extra = {}
        if args_file.is_file():
            try:
                ad = json.loads(args_file.read_text())
                for k in ("img_size", "batch_size", "accum_steps", "epochs1", "epochs2", "lr", "backbone_lr_mult", "weight_decay", "lam", "sigma", "patience", "heat_mode", "landmark_scheme", "landmark_source"):
                    if k in ad and ad[k] is not None:
                        extra[k] = ad[k]
                if "model" in ad:
                    extra["model_name"] = ad["model"]
                if "variant" in ad:
                    extra["variant"] = ad["variant"]
            except Exception:
                pass
        return self.start_training(resume=True, **extra)

    def stop_training(self) -> dict[str, Any]:
        if self.status not in ("running_stage1", "running_stage2", "paused"):
            return {"status": "error", "message": "No active training to stop"}
        self._stop_requested.set()
        self._append_log("Stop requested by user.")
        return {"status": "stop_requested"}

    def _run_training_loop(self, cfg: dict[str, Any]):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            df = pd.read_csv(cfg["splits"])
            trn = df[df.split == "train"]
            val = df[df.split == "val"]
            if cfg.get("max_samples"):
                ms = int(cfg["max_samples"])
                trn = trn.head(ms)
                val = val.head(ms)

            variant = cfg.get("variant")
            model_name = cfg.get("model", "osga")
            no_gat = variant == "no_gat"
            no_film = variant == "no_film"
            no_ordinal = variant == "no_ordinal"
            no_landmark = variant == "no_landmark"

            src = "none" if (model_name != "osga" or no_landmark) else str(cfg.get("landmark_source", "template"))
            landmark_scheme = str(cfg.get("landmark_scheme", "legacy13"))
            kw = dict(
                img_size=cfg["img_size"],
                landmark_source=src,
                landmark_csv=cfg.get("landmark_csv"),
                normalize_orientation=bool(cfg.get("normalize_orientation", False)),
                landmark_scheme=landmark_scheme,
            )
            tl = DataLoader(BoneAgeDataset(trn, train=True, **kw), cfg["batch_size"], shuffle=True)
            vl = DataLoader(BoneAgeDataset(val, train=False, **kw), cfg["batch_size"], shuffle=False)

            pretrained_req = bool(cfg.get("pretrained", True))
            detach_roi_coords = bool(cfg.get("detach_roi_coords", True))
            heat_mode = str(cfg.get("heat_mode", "standard"))
            mkw = dict(pretrained=pretrained_req)
            if model_name == "osga":
                mkw.update(
                    use_landmark=not no_landmark,
                    use_film=not no_film,
                    use_gat=not no_gat,
                    ordinal=not no_ordinal,
                    use_chron=False,
                    detach_roi_coords=detach_roi_coords,
                    heat_mode=heat_mode,
                    landmark_scheme=landmark_scheme,
                )
            try:
                model = build_model(model_name, **mkw).to(dev)
            except Exception as exc:
                if pretrained_req:
                    logger.warning(
                        "Could not load ImageNet-pretrained EfficientNetV2-S weights (%s); "
                        "falling back to from-scratch initialization (pretrained=False).",
                        exc,
                    )
                    mkw["pretrained"] = False
                    model = build_model(model_name, **mkw).to(dev)
                else:
                    raise

            e1 = int(cfg["epochs1"]) if (model_name == "osga" and not no_landmark) else 0
            e2 = int(cfg["epochs2"])
            E = e1 + e2
            self.total_epochs = E

            groups = [
                {"params": model.backbone_params(), "base_lr": cfg["lr"] * cfg["backbone_lr_mult"]},
                {"params": model.other_params(), "base_lr": cfg["lr"]},
            ]
            opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            use_amp = bool(cfg.get("amp", True)) and dev.type == "cuda"
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            st = {"epoch": 0, "best_mae": float("inf"), "best_s1_mse": float("inf"), "bad": 0, "history": []}
            last_ckpt = self.out_dir / "last.pt"
            best_ckpt = self.out_dir / "best.pt"

            if cfg["resume"] and last_ckpt.is_file():
                ck = torch.load(last_ckpt, map_location=dev, weights_only=False)
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                if "scaler" in ck:
                    scaler.load_state_dict(ck["scaler"])
                st = ck["state"]
                st.setdefault("best_s1_mse", float("inf"))
                self.history = st.get("history", [])
                self.best_mae = st.get("best_mae", float("inf"))
                self.best_s1_mse = st.get("best_s1_mse", float("inf"))
                self._append_log(f"Resumed {self.out_dir.name} at epoch {st['epoch']}/{E}")
            elif cfg.get("init_ckpt"):
                init_p = Path(cfg["init_ckpt"])
                if init_p.is_file():
                    ck = torch.load(init_p, map_location=dev, weights_only=False)
                    model.load_state_dict(ck["model"], strict=False)
                    self._append_log(f"Initialized weights from {init_p}")

            (self.out_dir / "args.json").write_text(json.dumps({
                **cfg, "landmark_source_effective": src,
            }, indent=2))
            self._append_log(f"Started training run={self.out_dir.name} model={model_name} variant={variant} bs={cfg['batch_size']}x{cfg.get('accum_steps',1)} E={e1}+{e2}")

            acc = max(1, int(cfg.get("accum_steps", 1)))
            for ep in range(st["epoch"], E):
                if self._stop_requested.is_set():
                    self.status = "stopped"
                    self.broadcast({"type": "status_change", "status": "stopped"})
                    break
                if self._pause_requested.is_set():
                    self.status = "paused"
                    self.broadcast({"type": "status_change", "status": "paused"})
                    break

                stage = 1 if ep < e1 else 2
                self.current_stage = stage
                self.current_epoch = ep + 1
                self.status = f"running_stage{stage}"

                T, t = (e1, ep) if stage == 1 else (e2, ep - e1)
                for g in opt.param_groups:
                    g["lr"] = cosine_lr(g["base_lr"], t, T, warm=1 if stage == 2 else 0)

                t0 = time.time()
                model.train()
                run_loss, run_heatmap, run_kl, run_ae, n_samples = 0.0, 0.0, 0.0, 0.0, 0
                num_batches = len(tl)
                self.total_batches = num_batches
                opt.zero_grad(set_to_none=True)

                for bidx, b in enumerate(tl, 1):
                    if self._stop_requested.is_set():
                        break
                    self.current_batch = bidx
                    b = to_device(b, dev)
                    with torch.autocast(device_type=dev.type, enabled=use_amp):
                        out = forward(model, b)
                        loss, parts = total_loss(
                            out, b, model, cfg["lam"], cfg["sigma"], stage,
                            kl_weight=float(cfg.get("kl_weight", 1.0)),
                            coord_weight=float(cfg.get("coord_loss_weight", 0.0)),
                        )
                    win_start = ((bidx - 1) // acc) * acc
                    win_len = min(acc, num_batches - win_start)
                    scaler.scale(loss / win_len).backward()
                    if (bidx % acc == 0) or (bidx == num_batches):
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)

                    bs = len(b["id"])
                    heat_mse, kl_loss = extract_loss_parts(parts, stage)
                    run_loss += float(loss.item()) * bs
                    run_heatmap += heat_mse * bs
                    run_kl += kl_loss * bs
                    if stage == 2 and "pred" in out:
                        run_ae += float((out["pred"].detach() - b["age"]).abs().sum().item())
                    n_samples += bs

                    if bidx % max(1, num_batches // 4) == 0 or bidx == num_batches:
                        self.broadcast({
                            "type": "batch_progress",
                            "epoch": ep + 1,
                            "stage": stage,
                            "batch": bidx,
                            "total_batches": num_batches,
                            "loss": round(float(loss.item()), 4),
                        })

                avg_train_loss = run_loss / max(1, n_samples)
                avg_heatmap_mse = run_heatmap / max(1, n_samples)
                avg_kl = run_kl / max(1, n_samples)

                rec: dict[str, Any] = {
                    "epoch": ep + 1,
                    "stage": stage,
                    "train_loss": round(avg_train_loss, 4),
                    "heatmap_mse": round(avg_heatmap_mse, 4),
                    "kl_loss": round(avg_kl, 4),
                    "lr": round(opt.param_groups[1]["lr"], 6),
                }
                if stage == 2:
                    rec["train_mae"] = round(run_ae / max(1, n_samples), 2)

                # Validation loss evaluation
                model.eval()
                v_loss, v_heat, v_n = 0.0, 0.0, 0
                with torch.no_grad():
                    for vb in vl:
                        vb = to_device(vb, dev)
                        with torch.autocast(device_type=dev.type, enabled=use_amp):
                            vo = forward(model, vb)
                            vl_t, vp = total_loss(vo, vb, model, cfg["lam"], cfg["sigma"], stage)
                        vbs = len(vb["id"])
                        v_loss += float(vl_t.item()) * vbs
                        v_heat += float(vp.get("heat", 0.0)) * vbs
                        v_n += vbs
                val_loss_avg = v_loss / max(1, v_n)
                val_heat_avg = v_heat / max(1, v_n)
                rec["val_loss"] = round(val_loss_avg, 4)
                rec["val_heatmap_mse"] = round(val_heat_avg, 4)

                if stage == 1:
                    if val_heat_avg < st["best_s1_mse"]:
                        st["best_s1_mse"] = val_heat_avg
                        self.best_s1_mse = val_heat_avg
                        torch.save({
                            "model": model.state_dict(),
                            "model_name": model_name,
                            "model_kwargs": {**mkw, "pretrained": False},
                            "img_size": cfg["img_size"],
                            "epoch": ep + 1,
                            "stage": 1,
                            "heatmap_mse": avg_heatmap_mse,
                            "val_heatmap_mse": val_heat_avg,
                        }, self.out_dir / "stage1_best.pt")
                        self.broadcast({"type": "checkpoint_saved", "checkpoint": "stage1_best.pt", "epoch": ep + 1})
                    torch.save({
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(),
                        "model_name": model_name,
                        "model_kwargs": {**mkw, "pretrained": False},
                        "img_size": cfg["img_size"],
                        "epoch": ep + 1,
                        "stage": 1,
                        "state": st,
                    }, self.out_dir / "stage1_last.pt")

                if stage == 2 and len(vl) > 0:
                    pred_df = predict_loader(model, vl, dev, amp=False)
                    m = metrics.basic(pred_df.true, pred_df.pred)
                    rec["val_mae"] = round(float(m["mae"]), 2)
                    rec["val_rmse"] = round(float(m["rmse"]), 2)
                    if m["mae"] < st["best_mae"]:
                        st["best_mae"] = m["mae"]
                        st["bad"] = 0
                        self.best_mae = m["mae"]
                        best_payload = {
                            "model": model.state_dict(),
                            "model_name": model_name,
                            "model_kwargs": {**mkw, "pretrained": False},
                            "img_size": cfg["img_size"],
                            "epoch": ep + 1,
                            "stage": 2,
                            "val_mae": m["mae"],
                            "val_rmse": m["rmse"],
                        }
                        torch.save(best_payload, best_ckpt)
                        torch.save(best_payload, self.out_dir / "stage2_best.pt")
                        self.broadcast({"type": "checkpoint_saved", "checkpoint": "best.pt", "epoch": ep + 1, "val_mae": rec["val_mae"]})
                    else:
                        st["bad"] += 1

                rec["duration_sec"] = round(time.time() - t0, 1)
                rec["sec"] = rec["duration_sec"]
                self.history.append(rec)
                st["history"] = self.history
                st["epoch"] = ep + 1

                last_payload = {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "state": st,
                }
                torch.save(last_payload, last_ckpt)
                if stage == 2:
                    torch.save(last_payload, self.out_dir / "stage2_last.pt")

                (self.out_dir / "history.json").write_text(json.dumps(self.history, indent=2))
                self._append_log(f"Epoch {ep + 1}/{E} [Stage {stage}] train_loss={rec['train_loss']:.4f} val_loss={rec['val_loss']:.4f}" + (f" val_mae={rec.get('val_mae'):.2f}m" if "val_mae" in rec else ""))
                self.broadcast({"type": "epoch_end", "metric": rec, "summary": self.get_status()})

                if stage == 2 and st["bad"] >= cfg["patience"]:
                    self._append_log(f"Early stopping triggered at epoch {ep + 1}")
                    break

            if not self._pause_requested.is_set() and not self._stop_requested.is_set():
                self.status = "completed"
                self._append_log("Training completed.")
                self.broadcast({"type": "status_change", "status": "completed"})
                if best_ckpt.is_file():
                    from .inference_service import inference_service
                    inference_service.reload(str(best_ckpt))

        except torch.cuda.OutOfMemoryError as oom:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            msg = f"CUDA Out-Of-Memory error: {oom}. Reduce batch_size (e.g. 6 or 8) and increase accum_steps."
            logger.exception(msg)
            self.status = "error"
            self.error_message = msg
            self._append_log(msg)
            self.broadcast({"type": "error", "message": msg})
        except Exception as e:
            logger.exception("Error in training loop: %s", str(e))
            self.status = "error"
            self.error_message = str(e)
            self._append_log(f"ERROR: {e}")
            self.broadcast({"type": "error", "message": str(e)})


training_manager = TrainingManager.get_instance()
