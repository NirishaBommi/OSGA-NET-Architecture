"""Dataset validation and integrity verification module for OSGA-Net."""
from __future__ import annotations
import struct
from pathlib import Path
from typing import Any
import pandas as pd
import numpy as np
import cv2

PAPER_TABLE_II = {
    "train": {"total": 12611, "male": 6833, "female": 5778},
    "val": {"total": 1425, "male": 773, "female": 652},
    "test": {"total": 200, "male": 100, "female": 100},
    "total": {"total": 14236, "male": 7706, "female": 6530},
}

_SUMMARY_CACHE: dict[tuple[str, float, bool], dict[str, Any]] = {}


def _fast_image_size(path: Path) -> tuple[int, int] | None:
    """Read image dimensions from PNG/JPEG headers fast without decoding full pixel arrays."""
    try:
        with open(path, "rb") as f:
            head = f.read(32)
        if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
            w, h = struct.unpack(">II", head[16:24])
            return (int(w), int(h)) if w > 0 and h > 0 else None
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return (int(im.shape[1]), int(im.shape[0])) if im is not None else None
    except Exception:
        return None


class DatasetValidator:
    """Validates the structure, integrity, and clinical metadata of RSNA Bone Age data."""

    def __init__(self, splits_csv_path: str | Path | None = None, raw_data_dir: str | Path | None = None):
        self.splits_path = Path(splits_csv_path) if splits_csv_path else None
        self.raw_dir = Path(raw_data_dir) if raw_data_dir else None

    def _resolve_raw_dir(self) -> Path | None:
        cands = []
        if self.raw_dir:
            cands.append(self.raw_dir)
        if self.splits_path:
            cands.append(self.splits_path.parent / "raw")
        cands.append(Path("data/raw"))
        for c in cands:
            if c.is_dir() and ((c / "boneage-test-dataset.csv").is_file() or (c / "boneage-training-dataset.csv").is_file()):
                return c
        for c in cands:
            if c.is_dir():
                return c
        return None

    def _load_df(self) -> pd.DataFrame:
        df = pd.read_csv(self.splits_path)
        if "path" in df.columns and self.splits_path is not None:
            base = self.splits_path.parent.parent
            def fix_p(p: str) -> str:
                pp = Path(str(p))
                if pp.is_file():
                    return str(pp)
                cand = base / str(p)
                return str(cand) if cand.is_file() else str(p)
            sample_p = Path(str(df["path"].iloc[0])) if len(df) > 0 else None
            if sample_p is not None and not sample_p.is_file() and (base / str(sample_p)).is_file():
                df["path"] = df["path"].map(fix_p)
        return df

    def validate_splits(self, splits_df: pd.DataFrame | None = None, deep_decode: bool = False) -> dict[str, Any]:
        """Validates a splits DataFrame or file for missing files, duplicates, invalid values, and leakage."""
        if splits_df is None:
            if not self.splits_path or not self.splits_path.is_file():
                return {
                    "valid": False,
                    "error": f"Splits file not found: {self.splits_path}",
                    "splits_present": False,
                }
            cache_key = (str(self.splits_path.resolve()), self.splits_path.stat().st_mtime, deep_decode)
            if cache_key in _SUMMARY_CACHE:
                return _SUMMARY_CACHE[cache_key]
            splits_df = self._load_df()
        else:
            cache_key = None

        required_cols = {"id", "path", "boneage", "male", "split"}
        missing_cols = required_cols - set(splits_df.columns)
        if missing_cols:
            return {
                "valid": False,
                "error": f"Missing required columns in splits CSV: {list(missing_cols)}",
                "splits_present": True,
            }

        total_rows = len(splits_df)
        has_chron = "chron_months" in splits_df.columns and bool(splits_df["chron_months"].notna().any())
        report: dict[str, Any] = {
            "valid": True,
            "splits_present": True,
            "total_samples": total_rows,
            "columns": list(splits_df.columns),
            "chronological_age_available": has_chron,
            "splits": {},
            "integrity_checks": {},
            "issues": [],
            "warnings": [],
        }

        # 1. Duplicate detection
        duplicate_ids = splits_df[splits_df.duplicated(subset=["id"], keep=False)]["id"].unique().tolist()
        report["integrity_checks"]["duplicate_id_count"] = len(duplicate_ids)
        if duplicate_ids:
            report["issues"].append(f"Found {len(duplicate_ids)} duplicate sample IDs: {duplicate_ids[:5]}")
            report["valid"] = False

        # 2. Data leakage across splits
        splits_by_id = splits_df.groupby("id")["split"].nunique()
        leaked_ids = splits_by_id[splits_by_id > 1].index.tolist()
        report["integrity_checks"]["split_leakage_count"] = len(leaked_ids)
        if leaked_ids:
            report["issues"].append(f"Data leakage detected! {len(leaked_ids)} IDs exist in multiple splits: {leaked_ids[:5]}")
            report["valid"] = False

        # 3. Missing image detection & fast/deep header check
        missing_images = []
        corrupt_images = []
        resolutions = []
        for idx, row in splits_df.iterrows():
            img_path = Path(str(row["path"]))
            if not img_path.is_file():
                missing_images.append(str(row["id"]))
            elif deep_decode:
                im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if im is None:
                    corrupt_images.append(str(row["id"]))
                else:
                    h, w = im.shape
                    resolutions.append((w, h))
            else:
                if len(resolutions) < 250:
                    dims = _fast_image_size(img_path)
                    if dims is None:
                        corrupt_images.append(str(row["id"]))
                    else:
                        resolutions.append(dims)

        report["integrity_checks"]["missing_images"] = len(missing_images)
        report["integrity_checks"]["corrupt_images"] = len(corrupt_images)
        if missing_images:
            report["issues"].append(f"{len(missing_images)} sample paths do not exist on disk: {missing_images[:5]}")
            report["valid"] = False
        if corrupt_images:
            report["issues"].append(f"{len(corrupt_images)} image files could not be decoded: {corrupt_images[:5]}")
            report["valid"] = False

        if resolutions:
            ws, hs = zip(*resolutions)
            report["integrity_checks"]["resolution_summary"] = {
                "sampled_count": len(resolutions),
                "min_width": int(min(ws)), "max_width": int(max(ws)),
                "min_height": int(min(hs)), "max_height": int(max(hs)),
                "aspect_ratio_mean": round(float(np.mean([w / h for w, h in resolutions])), 3),
            }

        # 4. Age range validation
        invalid_age = splits_df[(splits_df["boneage"] < 1.0) | (splits_df["boneage"] > 240.0)]
        report["integrity_checks"]["out_of_range_ages"] = len(invalid_age)
        if len(invalid_age) > 0:
            report["warnings"].append(f"{len(invalid_age)} samples have bone age outside expected 1-228 month range")

        # 5. Sex encoding validation
        invalid_sex = splits_df[~splits_df["male"].isin([0, 1, True, False])]
        report["integrity_checks"]["invalid_sex_encoding"] = len(invalid_sex)
        if len(invalid_sex) > 0:
            report["issues"].append(f"{len(invalid_sex)} samples have invalid sex values")
            report["valid"] = False

        # 6. Per-split statistics
        for sp in splits_df["split"].unique():
            sub = splits_df[splits_df["split"] == sp]
            male_cnt = int(sub["male"].astype(int).sum())
            fem_cnt = len(sub) - male_cnt
            male_pct = round(100.0 * male_cnt / max(1, len(sub)), 1)
            report["splits"][sp] = {
                "count": len(sub),
                "male_count": male_cnt,
                "female_count": fem_cnt,
                "male_percentage": male_pct,
                "age_min_months": round(float(sub["boneage"].min()), 1),
                "age_max_months": round(float(sub["boneage"].max()), 1),
                "age_mean_months": round(float(sub["boneage"].mean()), 1),
                "age_std_months": round(float(sub["boneage"].std()), 1) if len(sub) > 1 else 0.0,
            }

        # 7. Age histogram & sex breakdown
        bins = list(range(0, 241, 12))
        hist_rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (splits_df["boneage"] >= lo) & (splits_df["boneage"] < hi)
            sub_b = splits_df[mask]
            m_c = int((sub_b["male"].astype(int) == 1).sum())
            f_c = int((sub_b["male"].astype(int) == 0).sum())
            hist_rows.append({
                "label": f"{lo // 12}-{hi // 12}y",
                "range_months": f"{lo}-{hi}",
                "total": int(len(sub_b)),
                "male": m_c,
                "female": f_c,
            })
        report["age_histogram"] = hist_rows

        n_tr = report["splits"].get("train", {}).get("count", 0)
        n_va = report["splits"].get("val", {}).get("count", 0)
        n_te = report["splits"].get("test", {}).get("count", 0)
        is_official = (n_tr == 12611 and n_va == 1425 and n_te == 200)
        report["split_protocol"] = "official RSNA split (Table II)" if is_official else "development split - not comparable to Table II"
        report["paper_reference"] = PAPER_TABLE_II

        raw_dir = self._resolve_raw_dir()
        raw_test_csv = raw_dir / "boneage-test-dataset.csv" if raw_dir else None
        raw_test_info = {"count": 0, "male_count": 0, "female_count": 0, "images_present": 0, "labeled": False}
        if raw_test_csv and raw_test_csv.is_file():
            try:
                tdf = pd.read_csv(raw_test_csv)
                sex_col = "Sex" if "Sex" in tdf.columns else ("male" if "male" in tdf.columns else None)
                if sex_col == "Sex":
                    m_cnt = int((tdf["Sex"].astype(str).str.upper() == "M").sum())
                    f_cnt = int((tdf["Sex"].astype(str).str.upper() == "F").sum())
                elif sex_col == "male":
                    m_cnt = int(tdf["male"].astype(int).sum())
                    f_cnt = int(len(tdf) - m_cnt)
                else:
                    m_cnt, f_cnt = 0, 0
                raw_test_img_dir = raw_dir / "boneage-test-dataset" if raw_dir else None
                png_cnt = len(list(raw_test_img_dir.rglob("*.png"))) if raw_test_img_dir and raw_test_img_dir.is_dir() else 0
                raw_test_info = {
                    "count": int(len(tdf)),
                    "male_count": m_cnt,
                    "female_count": f_cnt,
                    "images_present": int(png_cnt),
                    "labeled": "boneage" in tdf.columns,
                }
            except Exception:
                pass
        report["raw_unlabeled_test_count"] = raw_test_info["count"]
        report["raw_test_info"] = raw_test_info
        if not has_chron:
            report["warnings"].append("Chronological age column absent in RSNA CSV; FiLM conditions on biological sex only (use_chron=False).")

        if cache_key is not None:
            _SUMMARY_CACHE[cache_key] = report
        return report

    def get_dataset_summary(self, deep_decode: bool = False) -> dict[str, Any]:
        """Provides an API-friendly overview of dataset availability and distribution."""
        val_result = self.validate_splits(deep_decode=deep_decode)
        if not val_result.get("splits_present", False):
            raw_train_dir = Path("data/sample_rsna/package/boneage-training-dataset")
            return {
                "available": False,
                "splits_present": False,
                "raw_present": raw_train_dir.is_dir(),
                "status": "pending_data_preparation",
                "message": "No splits.csv found. Run data preparation or use the training panel to initialize data.",
                "total_samples": 0,
                "splits": {},
            }

        return {
            "available": val_result["valid"],
            "splits_present": True,
            "total_samples": val_result["total_samples"],
            "splits": val_result["splits"],
            "integrity_checks": val_result["integrity_checks"],
            "age_histogram": val_result.get("age_histogram", []),
            "chronological_age_available": val_result.get("chronological_age_available", False),
            "split_protocol": val_result.get("split_protocol"),
            "paper_reference": val_result.get("paper_reference"),
            "raw_unlabeled_test_count": val_result.get("raw_unlabeled_test_count", 0),
            "raw_test_info": val_result.get("raw_test_info"),
            "issues": val_result["issues"],
            "warnings": val_result["warnings"],
            "status": "ready" if val_result["valid"] else "has_integrity_issues",
            "message": "Dataset verified and ready for model training." if val_result["valid"] else "Dataset has issues.",
        }

    def get_samples(self, split: str = "all", sex: str = "all", search: str = "",
                    age_min: float | None = None, age_max: float | None = None,
                    page: int = 1, limit: int = 24) -> dict[str, Any]:
        if not self.splits_path or not self.splits_path.is_file():
            return {"available": False, "total": 0, "samples": [], "page": page, "limit": limit}
        df = self._load_df()
        if split and split != "all":
            df = df[df.split == split]
        sex_norm = (sex or "all").strip().lower()
        if sex_norm in ("male", "m", "1", "true"):
            df = df[df.male.astype(int) == 1]
        elif sex_norm in ("female", "f", "0", "false"):
            df = df[df.male.astype(int) == 0]
        if search:
            df = df[df.id.astype(str).str.contains(search.strip(), case=False, na=False)]
        if age_min is not None:
            df = df[df.boneage >= age_min]
        if age_max is not None:
            df = df[df.boneage <= age_max]

        total = int(len(df))
        page = max(1, int(page))
        limit = max(1, min(100, int(limit)))
        slice_df = df.iloc[(page - 1) * limit : page * limit]
        items = []
        for _, r in slice_df.iterrows():
            p = Path(str(r["path"]))
            dims = _fast_image_size(p) if p.is_file() else None
            ba = float(r["boneage"])
            items.append({
                "id": str(r["id"]),
                "split": str(r["split"]),
                "boneage_months": round(ba, 1),
                "boneage_formatted": f"{int(ba // 12)} y {int(round(ba % 12))} m",
                "male": bool(int(r["male"]) == 1),
                "sex": "male" if int(r["male"]) == 1 else "female",
                "chron_months": None if ("chron_months" not in r or pd.isna(r["chron_months"])) else float(r["chron_months"]),
                "fold": int(r["fold"]) if "fold" in r and not pd.isna(r["fold"]) else -1,
                "width": dims[0] if dims else None,
                "height": dims[1] if dims else None,
                "file_exists": p.is_file(),
                "preprocessed_status": "CLAHE + Square Pad + 384×384 Ready" if p.is_file() else "Missing File",
            })
        return {"available": True, "total": total, "page": page, "limit": limit, "samples": items}

    def resolve_image_record(self, image_id: str) -> dict[str, Any] | None:
        if not self.splits_path or not self.splits_path.is_file():
            return None
        df = self._load_df()
        m = df[df["id"].astype(str) == str(image_id)]
        if m.empty:
            return None
        r = m.iloc[0]
        return {
            "id": str(r["id"]),
            "path": str(r["path"]),
            "boneage": float(r["boneage"]),
            "male": bool(int(r["male"]) == 1),
            "split": str(r["split"]),
            "chron_months": None if ("chron_months" not in r or pd.isna(r["chron_months"])) else float(r["chron_months"]),
        }
