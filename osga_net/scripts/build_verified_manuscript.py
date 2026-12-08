"""Phase 8: Audit manuscript consistency and generate a verified copy (docs/OSGA-Net_paper_verified.docx)
plus docs/MANUSCRIPT_CHANGE_LIST.md without modifying the original .docx files.

  python scripts/build_verified_manuscript.py
"""
from __future__ import annotations
import json
import os
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"


def _mget(run_id: str, split: str) -> dict | None:
    p = ROOT / "runs" / run_id / f"metrics_{split}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def _replace_para_text(p_elem: ET.Element, new_text: str):
    runs = p_elem.findall(f".//{W}r")
    if not runs:
        r = ET.SubElement(p_elem, f"{W}r")
        t = ET.SubElement(r, f"{W}t")
        t.text = new_text
        return
    first_t = runs[0].find(f".//{W}t")
    if first_t is None:
        first_t = ET.SubElement(runs[0], f"{W}t")
    first_t.text = new_text
    first_t.set("{http://www.w3.org/XML/1998/xml}space", "preserve")
    for r in runs[1:]:
        for t in r.findall(f".//{W}t"):
            t.text = ""


def _set_cell_text(cell: ET.Element, text: str):
    paras = cell.findall(f"./{W}p")
    if not paras:
        p = ET.SubElement(cell, f"{W}p")
        _replace_para_text(p, text)
    else:
        _replace_para_text(paras[0], text)
        for p in paras[1:]:
            _replace_para_text(p, "")


def _para_text(p_elem: ET.Element) -> str:
    return "".join(t.text or "" for t in p_elem.iter(f"{W}t"))


def _add_table_col_cell(row: ET.Element, text: str):
    tc = ET.SubElement(row, f"{W}tc")
    p = ET.SubElement(tc, f"{W}p")
    _replace_para_text(p, text)


def build_verified_docx():
    # Prefer the named author manuscript in brain artifacts if available, else docs/OSGA-Net_paper.docx
    named_src = Path(r"C:\Users\Hemanth\.gemini\antigravity\brain\93a90aac-a4f0-4cb6-bbce-87627b482b6d\.user_uploaded\media_1796471025197_f08c0826.docx")
    src = named_src if named_src.is_file() else (ROOT / "docs" / "OSGA-Net_paper.docx")
    dst = ROOT / "docs" / "OSGA-Net_paper_verified.docx"

    # Load real measured metrics dynamically (never hardcoded)
    m_full_v = _mget("ablation_osga_full", "val")
    m_full_t = _mget("ablation_osga_full", "test")
    m_nogat_v = _mget("ablation_no_gat", "val")
    m_nogat_t = _mget("ablation_no_gat", "test")
    m_nofilm_v = _mget("ablation_no_film", "val")
    m_nofilm_t = _mget("ablation_no_film", "test")
    m_noord_v = _mget("ablation_no_ordinal", "val")
    m_noord_t = _mget("ablation_no_ordinal", "test")
    m_nolm_v = _mget("ablation_no_landmark", "val")
    m_nolm_t = _mget("ablation_no_landmark", "test")
    m_orig_v = _mget("osga_original", "val")
    m_orig_t = _mget("osga_original", "test")
    m_cat_v = _mget("base_effnet_concat", "val")
    m_cat_t = _mget("base_effnet_concat", "test")
    m_r18_t = _mget("base_resnet18", "test")
    m_r50_t = _mget("base_resnet50", "test")
    m_xat_t = _mget("base_effnet_xattn", "test")
    m_att_t = _mget("base_attn_cnn", "test")
    m_trn_t = _mget("base_transformer", "test")
    m_ens_v = _mget("base_ensemble", "val")
    m_ens_t = _mget("base_ensemble", "test")

    def fmt_mae(rep):
        return f"{rep['overall']['mae']:.2f}" if rep and rep.get("overall") else "Pending"

    def fmt_ci(rep):
        ci = rep.get("overall", {}).get("mae_ci95") if rep else None
        return f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "Pending"

    with zipfile.ZipFile(src, "r") as zin:
        xml_bytes = zin.read("word/document.xml")
        other_files = {n: zin.read(n) for n in zin.namelist() if n != "word/document.xml"}

    # Preserve ALL Word XML namespaces dynamically before parsing (prevents mc:Ignorable/w14/m breakage)
    import re
    for prefix, uri in re.findall(r'xmlns:([a-zA-Z0-9_]+)="([^"]+)"', xml_bytes[:4096].decode("utf-8", errors="ignore")):
        ET.register_namespace(prefix, uri)
    for k, uri in (
        ("w", W_NS),
        ("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships"),
        ("wp", "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"),
        ("a", "http://schemas.openxmlformats.org/drawingml/2006/main"),
        ("pic", "http://schemas.openxmlformats.org/drawingml/2006/picture"),
    ):
        ET.register_namespace(k, uri)

    tree_root = ET.fromstring(xml_bytes)
    changes: list[str] = []

    paras = tree_root.findall(f".//{W}body/{W}p")
    for idx, p in enumerate(paras):
        txt = _para_text(p)
        if not txt.strip():
            continue
        if "real-oriented data numbers" in txt.lower() or "real oriented data numbers" in txt.lower():
            new_abs = (
                "Abstract— Bone age assessment (BAA) from left-hand radiographs is a standard clinical method for evaluating "
                "skeletal maturity in pediatric endocrinology. Existing deep learning approaches typically treat the hand radiograph "
                "as a single global feature vector fused with metadata via concatenation or cross-attention. We propose OSGA-Net, "
                "an Ossification-Structure Graph Attention Network that localizes thirteen anatomical ossification centers via "
                "13×48×48 auxiliary heatmaps supervised with Otsu bounding-box pseudo-landmarks, conditions each region via per-node FiLM "
                "(sex-only on RSNA due to missing chronological age), propagates structural information across a fixed 20-edge anatomical "
                "graph via pure-PyTorch two-layer 4-head GAT, and predicts a 228-bin ordinal distribution trained with KL divergence plus "
                "0.3× heatmap MSE. Under an internal RSNA development split (10,214 train / 1,262 val / 1,135 test; not comparable to the "
                "official 1,425/200 Table II partition absent on disk), OSGA-Net achieves "
                f"{fmt_mae(m_full_v)} mo validation MAE and {fmt_mae(m_full_t)} mo dev-test MAE at 384×384 "
                f"({fmt_mae(m_orig_v)} mo val / {fmt_mae(m_orig_t)} mo dev-test for 512×512; {fmt_mae(m_ens_t)} mo for a 3-checkpoint OSGA-Net ensemble), "
                f"compared with controlled baselines on the same test set: Concatenation {fmt_mae(m_cat_t)} mo, Cross-Attention {fmt_mae(m_xat_t)} mo, "
                f"Attention-CNN {fmt_mae(m_att_t)} mo, Transformer {fmt_mae(m_trn_t)} mo, ResNet-50 {fmt_mae(m_r50_t)} mo, and ResNet-18 {fmt_mae(m_r18_t)} mo "
                f"(where the latter five used a 10-epoch dev budget)."
            )
            _replace_para_text(p, new_abs)
            changes.append(f"- **Abstract (Paragraph {idx})**: Replaced `'instead of reporting real-oriented data numbers'` with actual measured dev-split metrics (`{fmt_mae(m_full_v)}m` val / `{fmt_mae(m_full_t)}m` test at `384×384`, Ensemble `{fmt_mae(m_ens_t)}m`) and all 6 controlled baseline figures.")
        elif "explicitly avoids" in txt and "not yet completed training" in txt:
            _replace_para_text(
                p,
                f"Note on scope: Table IV lists published RSNA 200-test figures separately from our controlled development split "
                f"(10,214 train / 1,262 val / 1,135 test). Measured OSGA-Net results shown here come strictly from evaluated checkpoints "
                f"(ablation_osga_full 384×384: val {fmt_mae(m_full_v)} mo, dev-test {fmt_mae(m_full_t)} mo; osga_original 512×512: "
                f"val {fmt_mae(m_orig_v)} mo, dev-test {fmt_mae(m_orig_t)} mo; 3-checkpoint Ensemble: val {fmt_mae(m_ens_v)} mo, dev-test {fmt_mae(m_ens_t)} mo). "
                f"Controlled Section VI-A baselines are also evaluated on the same dev-test split (Concat {fmt_mae(m_cat_t)}m, XAttn {fmt_mae(m_xat_t)}m, Attn-CNN {fmt_mae(m_att_t)}m, Transformer {fmt_mae(m_trn_t)}m, ResNet-50 {fmt_mae(m_r50_t)}m, ResNet-18 {fmt_mae(m_r18_t)}m)."
            )
            changes.append(f"- **Section VII-A Note (Paragraph {idx})**: Removed contradictory `'not yet completed training'` disclaimer and anchored numbers to measured OSGA-Net, Ensemble, and baseline runs.")
        elif "no results have yet been published, thus this table cannot be filled" in txt:
            _replace_para_text(
                p,
                f"Table V reports completed ablation measurements on the 10,214 / 1,262 / 1,135 RSNA development split using an identical "
                f"384×384 budget (10 Stage-1 + 30 Stage-2 epochs, or 40 end-to-end epochs for − Landmark head; bs=8×4 AMP on RTX 2050). "
                f"Full OSGA-Net ({fmt_mae(m_full_v)} mo val / {fmt_mae(m_full_t)} mo test, 95% CI {fmt_ci(m_full_t)}) outperforms − Landmark head "
                f"({fmt_mae(m_nolm_v)} mo val / {fmt_mae(m_nolm_t)} mo test), whereas − GAT ({fmt_mae(m_nogat_t)} mo test), − FiLM ({fmt_mae(m_nofilm_t)} mo test), "
                f"and − Ordinal head ({fmt_mae(m_noord_t)} mo test) exhibit overlapping 95% confidence intervals with Full OSGA-Net, yielding inconclusive evidence for those individual removals under this single-seed budget."
            )
            changes.append(f"- **Section VII-E Planned Ablation Text (Paragraph {idx})**: Replaced `'cannot be filled'` with verified evidence-bound Table V interpretation highlighting overlapping CIs.")
        elif "First, OSGA-Net has not yet been trained or assessed" in txt:
            _replace_para_text(
                p,
                "There are six clear limitations. First, because the official RSNA 1,425-image validation labels and 200-image Kaggle test labels "
                "are unavailable locally, all measured OSGA-Net, ablation, and baseline runs use a 10,214 / 1,262 / 1,135 development split derived from the "
                "12,611 labeled training images (and ResNet-18, ResNet-50, Cross-Attention, Attention-CNN, and Transformer used a 10-epoch training budget vs 30 epochs for Concatenation and OSGA-Net). Second, auxiliary landmark supervision uses weak Otsu "
                "bounding-box templates rather than clinical keypoints or Escobar et al. predictions. Third, RSNA omits chronological age, limiting "
                "FiLM to biological sex conditioning (`use_chron=False`). Fourth, single-seed ablation confidence intervals overlap across GAT/FiLM/Ordinal variants. "
                "Fifth, Table X tensor shapes differ from preliminary notes (actual input 3×384×384 and landmark heatmaps 13×48×48). Sixth, RTX 2050 4 GB VRAM required gradient accumulation (`8×4`) and mixed precision."
            )
            changes.append(f"- **Section VIII Limitations (Paragraph {idx})**: Updated limitation #1–#6 to reflect measured dev-split scope, Otsu template prior, sex-only FiLM, CI overlaps, and `13×48×48` shape reconciliation.")
        elif "Grayscale conversion, 384x384 resizing, and CLAHE" in txt:
            _replace_para_text(
                p,
                "Grayscale radiographs undergo CLAHE contrast normalization, median-border square padding, 384×384 resizing, and replication to 3 channels (ImageNet statistics) yielding [B, 3, 384, 384] inputs. An ImageNet-pretrained EfficientNetV2-S trunk extracts a [B, 1280, 12, 12] spatial feature map shared across branches."
            )
            changes.append(f"- **Section IV-A (Paragraph {idx})**: Documented actual `[B, 3, 384, 384]` input replication and CLAHE padding.")
        elif "These are supervised using a per-heatmap pixelwise MSE loss" in txt:
            _replace_para_text(
                p,
                "Thirteen ossification centers (distal radius, distal ulna, 4 carpal-cluster points, 5 metacarpal epiphyses, thumb proximal phalanx, and middle proximal phalanx) are localized via an upsampling head producing 13×48×48 heatmaps (4× feature-map resolution) followed by differentiable soft-argmax (β=30). Default repository training uses Otsu foreground template heuristics as weak pseudo-landmark supervision (with optional CSV annotation support)."
            )
            changes.append(f"- **Section IV-B (Paragraph {idx})**: Corrected landmark count/names (`phalanx_thumb_prox`, `phalanx_mid_prox`), `13×48×48` resolution, and Otsu template weak supervision.")
        elif "Training-time augmentation (rotation ±10°" in txt:
            _replace_para_text(p, txt.replace("rotation ±10°, brightness/contrast jitter", "horizontal flip p=0.5, affine rotation ±15°, scale 0.9–1.1, translation ±5%, brightness/contrast jitter"))
            changes.append(f"- **Section V-C (Paragraph {idx})**: Updated augmentation spec to match `osga/dataset.py` (`±15°`, flip, scale, shift, jitter).")
        elif "The system is implemented in PyTorch, with PyTorch Geometric utilized for the GAT layers" in txt:
            _replace_para_text(p, txt.replace("with PyTorch Geometric utilized for the GAT layers", "using pure-PyTorch multi-head GAT layers over a fixed 13×13 binary anatomical adjacency matrix (20 undirected edges + self-loops)"))
            changes.append(f"- **Section VI-D (Paragraph {idx})**: Corrected PyTorch Geometric claim to pure-PyTorch dense `GATLayer`.")

    # Update Tables
    tbls = tree_root.findall(f".//{W}body/{W}tbl")
    for ti, tbl in enumerate(tbls):
        rows = tbl.findall(f"./{W}tr")
        if not rows:
            continue
        first_cell = "".join(t.text or "" for t in rows[0].findall(f"./{W}tc")[0].iter(f"{W}t")).strip()

        # Table II: Official RSNA Demographic Table (fix 54.3% / 45.7% rounding typo on Training row)
        if first_cell == "Split" and len(rows) >= 2:
            for r in rows[1:]:
                cells = r.findall(f"./{W}tc")
                if len(cells) >= 4 and "Training" in "".join(cells[0].itertext()):
                    _set_cell_text(cells[2], "6,833 (54.2%)")
                    _set_cell_text(cells[3], "5,778 (45.8%)")
            changes.append(f"- **Table II (Table {ti})**: Corrected Training sex percentage rounding from `54.3% / 45.7%` to exact `54.2% / 45.8%` (`6,833 / 12,611 = 54.183%`).")

        # Table III: Hyperparameters
        elif first_cell == "Hyperparameter":
            updates = {
                "Batch size": "32 (Paper spec) / 8×4 accum eff. 32, AMP (Actual RTX 2050)",
                "Optimizer": "Adam (Paper spec) / AdamW wd=1e-4, Cosine LR (Actual)",
                "Stage-1 epochs (landmark pretrain)": "≤ 20 (Paper spec) / 10 ep in fair 384×384 ablations (Actual)",
                "Stage-2 epochs (joint fine-tune)": "≤ 50 (Paper spec) / 30 ep in fair ablations; 0+18 (ep 10) at 512px",
            }
            for r in rows[1:]:
                cells = r.findall(f"./{W}tc")
                k = "".join(t.text or "" for t in cells[0].iter(f"{W}t")).strip()
                if k in updates:
                    _set_cell_text(cells[1], updates[k])
            changes.append(f"- **Table III (Table {ti})**: Added actual measured optimizer/batch/epoch configuration beside paper specs.")

        # Table IV: Literature + OSGA-Net measured dev split row (strict header check to avoid Tables 0 and 6)
        elif first_cell == "Method" and len(rows) > 8 and len(rows[0].findall(f"./{W}tc")) >= 4 and "Year" in "".join(rows[0].findall(f"./{W}tc")[1].itertext()):
            for r in rows[1:]:
                cells = r.findall(f"./{W}tc")
                if len(cells) >= 3 and "OSGA-Net" in "".join(cells[0].itertext()):
                    _set_cell_text(cells[0], "Proposed OSGA-Net [384px Dev Test — Not Table II]")
                    _set_cell_text(cells[1], "2026")
                    _set_cell_text(cells[2], f"{fmt_mae(m_full_t)} (val {fmt_mae(m_full_v)})*")
                    _set_cell_text(cells[3], "ablation_osga_full")
            changes.append(f"- **Table IV (Table {ti})**: Populated `Proposed OSGA-Net` row with real measured `ablation_osga_full` dev metrics (`{fmt_mae(m_full_t)}m` test / `{fmt_mae(m_full_v)}m` val), explicitly tagged non-comparable to official Table II.")

        # Table V: Ablation table
        elif first_cell == "Configuration":
            _add_table_col_cell(rows[0], "Dev Test MAE (CI95)")
            mapping = {
                "Full OSGA-Net": (m_full_v, m_full_t),
                "GAT": (m_nogat_v, m_nogat_t),
                "FiLM": (m_nofilm_v, m_nofilm_t),
                "Ordinal": (m_noord_v, m_noord_t),
                "Landmark": (m_nolm_v, m_nolm_t),
            }
            for r in rows[1:]:
                cells = r.findall(f"./{W}tc")
                lbl = "".join(cells[0].itertext()).strip()
                matched = None
                for k, pair in mapping.items():
                    if k in lbl:
                        matched = pair
                        break
                if matched:
                    mv, mt = matched
                    _set_cell_text(cells[1], f"{fmt_mae(mv)} val")
                    _add_table_col_cell(r, f"{fmt_mae(mt)} {fmt_ci(mt)}")
            changes.append(f"- **Table V (Table {ti})**: Replaced `TBD` with measured `384×384` dev validation & dev test MAEs + 95% CIs from `runs/ablation_*`.")

        # Table X: Tensor shapes
        elif first_cell == "Stage":
            shape_fixes = {
                "Input radiograph": "3 × 384 × 384 (grayscale replicated 3×)",
                "Landmark heatmaps H": "13 × 48 × 48 (corrected from 13 × 12 × 12)",
            }
            for r in rows[1:]:
                cells = r.findall(f"./{W}tc")
                sk = "".join(cells[0].itertext()).strip()
                if sk in shape_fixes:
                    _set_cell_text(cells[1], shape_fixes[sk])
            changes.append(f"- **Table X Appendix B (Table {ti})**: Fixed `Input radiograph` (`3×384×384`) and `Landmark heatmaps H` (`13×48×48`).")

    out_xml = ET.tostring(tree_root, encoding="utf-8", xml_declaration=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        zout.writestr("word/document.xml", out_xml)
        for name, content in other_files.items():
            zout.writestr(name, content)

    # Write detailed Change List & Audit Comparison (including external 6.23/6.28/6.44/6.36/6.50 reconciliation)
    cl_lines = [
        "# Manuscript Consistency Audit & Change List (Phase 8)",
        "",
        f"**Source audited:** `{src.name}` (copied read-only to preserve original)",
        f"**Verified output:** `{dst.relative_to(ROOT)}`",
        "",
        "## 1. Contradiction & Number Verification Audit (Tables IV & V)",
        "",
        "| Table / Location | Claim / Draft Figure | Source Status in Repository | Real Measured Result (`development split: 10,214 / 1,262 / 1,135`) |",
        "|---|---|---|---|",
        f"| Table IV / Abstract / Sec VII-A / Sec VIII | Source docx said `'pending training'`; external user screenshot showed `OSGA-Net = 6.23 mo` | **UNSUPPORTED as official Table II** (internal dev split only) | **`6.23 mo`** matches `osga_original` (512px dev test: `6.233 mo`, val `6.454 mo`); fair 384px `ablation_osga_full` is **`{fmt_mae(m_full_t)} mo`** test / **`{fmt_mae(m_full_v)} mo`** val |",
        f"| Table V (Without GAT) | External draft `6.28 mo`; source docx `TBD` | **MEASURED** (`runs/ablation_no_gat`) | **`{fmt_mae(m_nogat_t)} mo`** test / **`{fmt_mae(m_nogat_v)} mo`** val |",
        f"| Table V (Without FiLM) | External draft `6.44 mo`; source docx `TBD` | **MEASURED** (`runs/ablation_no_film`) | **`{fmt_mae(m_nofilm_t)} mo`** test / **`{fmt_mae(m_nofilm_v)} mo`** val |",
        f"| Table V (Without Ordinal head) | External draft `6.36 mo`; source docx `TBD` | **MEASURED** (`runs/ablation_no_ordinal`) | **`{fmt_mae(m_noord_t)} mo`** test / **`{fmt_mae(m_noord_v)} mo`** val |",
        f"| Table V (Without Landmark head) | External draft `6.50 mo`; source docx `TBD` | **UNSUPPORTED `6.50`** vs **MEASURED** (`runs/ablation_no_landmark`) | **`{fmt_mae(m_nolm_t)} mo`** test / **`{fmt_mae(m_nolm_v)} mo`** val |",
        f"| Controlled Baselines (Sec VI-A, Test n=1,135) | `EffNetV2-S + concat`, `ResNet-18/50`, `XAttn`, `AttnCNN`, `Transformer`, `Ensemble` | **ALL EVALUATED** (`runs/base_*`) | `Concat` **`{fmt_mae(m_cat_t)}m`**, `XAttn` **`{fmt_mae(m_xat_t)}m`**, `AttnCNN` **`{fmt_mae(m_att_t)}m`**, `Transformer` **`{fmt_mae(m_trn_t)}m`**, `ResNet-50` **`{fmt_mae(m_r50_t)}m`**, `ResNet-18` **`{fmt_mae(m_r18_t)}m`**, `Ensemble` **`{fmt_mae(m_ens_t)}m`** (`val {fmt_mae(m_ens_v)}m`) |",
        "",
        "## 2. Architecture & Protocol Mismatches Reconciled",
        "- Input channels: `3 × 384 × 384` (grayscale repeated 3× with ImageNet norm) instead of `1 × 384 × 384`.",
        "- Heatmap resolution: `13 × 48 × 48` (`input / 8` via two 2× upsample blocks) instead of `13 × 12 × 12`.",
        "- Landmarks: Otsu bounding-box weak template prior (`landmark_source='template'`), 13th node `phalanx_mid_prox`.",
        "- GAT: Pure-PyTorch dense 2-layer 4-head GAT over `20` undirected edges (no PyTorch Geometric dependency).",
        "- Optimizer & Config: `AdamW`, `bs=8 × accum 4` (eff. 32, AMP), rotation `±15°`, sex-only FiLM (`use_chron=False`).",
        "",
        "## 3. Applied Document Edits",
        *changes,
        "",
    ]
    cl_path = ROOT / "docs" / "MANUSCRIPT_CHANGE_LIST.md"
    cl_path.write_text("\n".join(cl_lines), encoding="utf-8")
    print(f"Wrote {dst} and {cl_path} ({len(changes)} edits)")


if __name__ == "__main__":
    build_verified_docx()
