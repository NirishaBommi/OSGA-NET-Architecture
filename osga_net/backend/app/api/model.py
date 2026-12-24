from __future__ import annotations
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from osga.landmarks import NUM_NODES, get_landmark_scheme
from osga.validation import DatasetValidator
from ..core.config import settings
from ..core.deps import get_db
from ..db.models import Assessment
from ..services.inference_service import inference_service
from ..schemas.model_info import ModelStatusResponse, ModelArchitectureResponse, GraphEdge

router = APIRouter(tags=["Model & Interpretability"])


@router.get("/model/status", response_model=ModelStatusResponse)
def get_model_status():
    return inference_service.get_status()


@router.get("/model/architecture", response_model=ModelArchitectureResponse)
def get_model_architecture(run: str | None = Query(None)):
    status = inference_service.get_status()
    S = status["img_size"]
    scheme = status.get("landmark_scheme", "legacy13")
    if run:
        pred = inference_service.get_predictor(run_id=run)
        if pred is not None and hasattr(pred, "model"):
            scheme = getattr(pred.model, "landmark_scheme", "legacy13")
        else:
            import json
            args_f = Path(settings.RUNS_DIR) / run / "args.json"
            if args_f.is_file():
                try:
                    scheme = json.loads(args_f.read_text()).get("landmark_scheme") or "legacy13"
                except Exception:
                    pass
    scheme_info = get_landmark_scheme(scheme)
    node_names = scheme_info["node_names"]
    specs = scheme_info["specs"]
    edges = scheme_info["edges"]
    disp_base = int(scheme_info["display_index_base"])
    hf = S // 32
    hh = S // 8

    edge_list = [
        GraphEdge(
            source=i,
            target=j,
            name_source=node_names[i],
            name_target=node_names[j],
        )
        for i, j in edges
    ]

    nodes_metadata = []
    for i, name in enumerate(node_names):
        spec = specs[i]
        nodes_metadata.append({
            "id": i,
            "display_index": i + disp_base,
            "name": name,
            "display_name": spec["display_name"],
            "region_type": spec["region_group"],
            "color": spec["color"],
            "anatomical_definition": spec["anatomical_definition"],
        })

    # Compute exact live parameter counts from loaded model if available
    param_counts = {}
    if inference_service.predictor is not None and hasattr(inference_service.predictor, "model"):
        m = inference_service.predictor.model
        def _cnt(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0
        param_counts = {
            "backbone": _cnt(getattr(m, "backbone", None)),
            "landmark_head": _cnt(getattr(m, "heat_head", None)) + _cnt(getattr(m, "coord_embed", None)),
            "roi_align": 0,
            "film": _cnt(getattr(m, "meta_mlp", None)) + _cnt(getattr(m, "film", None)) + (m.node_emb.numel() if hasattr(m, "node_emb") else 0),
            "gat": _cnt(getattr(m, "gat1", None)) + _cnt(getattr(m, "gat2", None)),
            "ordinal_head": _cnt(getattr(m, "readout", None)) + _cnt(getattr(m, "head", None)),
            "total": _cnt(m),
        }

    layers = [
        {
            "id": "backbone",
            "name": "EfficientNetV2-S Backbone",
            "type": "CNN Feature Extractor",
            "input_shape": f"[B, 3, {S}, {S}] (grayscale repeated 3×, CLAHE + ImageNet norm)",
            "output_shape": f"[B, 1280, {hf}, {hf}]",
            "description": "Shared EfficientNetV2-S trunk pre-trained on ImageNet. Note: paper Table X notes 1×384×384; code repeats grayscale across 3 RGB channels.",
            "source_file": "osga/model.py:effnet_features & osga/dataset.py:to_tensor",
            "equation": "feat = Backbone(X)",
            "params": param_counts.get("backbone"),
        },
        {
            "id": "landmark_head",
            "name": "Auxiliary Landmark Head & Soft-Argmax",
            "type": "Heatmap Regression",
            "input_shape": f"[B, 1280, {hf}, {hf}]",
            "output_shape": f"[B, 13, {hh}, {hh}] + [B, 13, 2]",
            "description": f"Two Conv+BN+ReLU+Upsample(2x) blocks output 13×{hh}×{hh} Gaussian heatmaps (note: paper Table X says 13×12×12, whereas actual model upsamples 4× to {hh}×{hh}). Soft-argmax (β=30) yields normalized (x,y).",
            "source_file": "osga/model.py:heat_head, soft_argmax",
            "equation": "Coords = SoftArgmax(Upsample4x(feat))",
            "params": param_counts.get("landmark_head"),
        },
        {
            "id": "roi_align",
            "name": "Heatmap-Guided RoIAlign Pooling",
            "type": "Anatomical Node Extractor",
            "input_shape": f"[B, 1280, {hf}, {hf}] + [B, 13, 2] Coords",
            "output_shape": "[B, 13, 1280]",
            "description": "Builds square boxes (half=0.17×Wf) centered at soft-argmax coordinates, runs torchvision.ops.roi_align(output_size=2, aligned=True), averages spatial cells, and adds Linear(2→1280) coordinate embedding.",
            "source_file": "osga/model.py:node_features",
            "equation": "v_i = mean(RoIAlign(feat, box_i)) + Embed(c_i)",
            "params": param_counts.get("roi_align"),
        },
        {
            "id": "film",
            "name": "Per-Node FiLM Metadata Conditioning",
            "type": "Feature-wise Linear Modulation",
            "input_shape": "[B, 13, 1280] + [Sex, ChronNorm, ChronMask]",
            "output_shape": "[B, 13, 1280]",
            "description": "Encodes clinical metadata via MLP(3→64→128), adds learned per-node embeddings (13×128), and predicts affine scale γ and shift β (Linear 128→2560, zero-init). RSNA training uses sex only (use_chron=False).",
            "source_file": "osga/model.py:meta_mlp, film",
            "equation": "v'_i = (1 + γ_i) ⊙ v_i + β_i",
            "params": param_counts.get("film"),
        },
        {
            "id": "gat",
            "name": "2-Layer Structural GAT (Pure PyTorch)",
            "type": "Graph Attention Network",
            "input_shape": "[B, 13, 1280] over 20 Undirected Edges",
            "output_shape": "[B, 13, 1024]",
            "description": "Two dense multi-head GAT layers (4 heads × 256 = 1024 dim) with LeakyReLU(0.2) attention masked to fixed 13×13 anatomical adjacency + residual + LayerNorm + ELU.",
            "source_file": "osga/model.py:GATLayer & osga/landmarks.py:EDGES",
            "equation": "h_i^(l+1) = LayerNorm(ELU(Σ α_ij W h_j + res(h_i)))",
            "params": param_counts.get("gat"),
        },
        {
            "id": "ordinal_head",
            "name": "Readout & Ordinal Age Distribution Head",
            "type": "Ordinal Softmax Density Head",
            "input_shape": "[B, 13, 1024]",
            "output_shape": "[B, 228] + Scalar μ, σ",
            "description": "Attention readout pools 13 nodes to [B, 1024], MLP (1024→512→228) emits softmax probabilities over months 1..228, yielding E[y] and spread σ=√Var(p). Trained via KL(soft_label||p) + 0.3×heatmap MSE.",
            "source_file": "osga/model.py:readout, head & osga/losses.py",
            "equation": "μ = Σ k·p(k),  σ = sqrt(Σ p(k)(k − μ)²)",
            "params": param_counts.get("ordinal_head"),
        },
    ]

    return {
        "model_name": "OSGA-Net",
        "img_size": S,
        "backbone": "EfficientNetV2-S (ImageNet-1K pre-trained)",
        "num_nodes": NUM_NODES,
        "num_edges": len(edges),
        "landmark_scheme": scheme,
        "display_index_base": disp_base,
        "nodes": nodes_metadata,
        "edges": edge_list,
        "num_bins": 228,
        "layers": layers,
        "total_params": param_counts.get("total"),
    }


def _resolve_image_and_meta(image_id: str, db: Session, sex: str | None = None):
    splits_path = settings.SPLITS_CSV if settings.SPLITS_CSV.is_file() else Path("data/splits.csv")
    rec = DatasetValidator(splits_csv_path=splits_path).resolve_image_record(image_id)
    if rec:
        male = rec["male"] if sex is None else (sex.lower() in ("male", "m", "1", "true"))
        return Path(rec["path"]), male, rec.get("chron_months"), rec.get("boneage")
    assess = db.query(Assessment).filter(Assessment.id == image_id).first()
    if assess and assess.image_filename:
        p = settings.UPLOAD_DIR / assess.image_filename
        if p.is_file():
            male = (assess.patient_sex == "male") if sex is None else (sex.lower() in ("male", "m", "1", "true"))
            return p, male, assess.chronological_age_months, assess.reference_bone_age_months
    raise HTTPException(status_code=404, detail=f"Image ID '{image_id}' not found in dataset splits or uploads.")


@router.get("/landmarks/validate")
def validate_landmarks_endpoint(
    run: str | None = Query(None),
    split: str = Query("val"),
    landmark_csv: str | None = Query(None),
    max_samples: int = Query(25, ge=1, le=500),
):
    resolved = inference_service.resolve_checkpoint(run_id=run)
    if resolved is None:
        raise HTTPException(status_code=503, detail="Checkpoint not found for landmark validation.")
    splits_path = settings.SPLITS_CSV if settings.SPLITS_CSV.is_file() else Path("data/splits.csv")
    base_dir = Path(__file__).resolve().parent.parent.parent.parent
    csv_path = landmark_csv
    if not csv_path:
        default_csv = base_dir / "data" / "landmark_annotations.csv"
        if default_csv.is_file():
            csv_path = str(default_csv)
    import scripts.validate_landmarks as val_lm
    return val_lm.validate(
        str(resolved),
        str(splits_path),
        split=split,
        landmark_csv=csv_path,
        max_samples=max_samples,
    )


@router.get("/landmarks/{image_id}")
def get_landmarks_inspection(
    image_id: str,
    run: str | None = Query(None),
    ckpt: str | None = Query(None),
    sex: str | None = Query(None),
    normalize_orientation: bool = Query(False),
    landmark_csv: str | None = Query(None),
    db: Session = Depends(get_db),
):
    img_path, male, chron, ref_age = _resolve_image_and_meta(image_id, db, sex=sex)
    try:
        xai = inference_service.extract_xai(
            img_path,
            male=male,
            chron_months=chron,
            run_id=run,
            ckpt_path=ckpt,
            reference_boneage=ref_age,
            image_id=image_id,
            normalize_orientation=normalize_orientation,
            landmark_csv=landmark_csv,
        )
        return {"image_id": image_id, **xai}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/graph-attention/{image_id}")
def get_graph_attention_inspection(
    image_id: str,
    run: str | None = Query(None),
    ckpt: str | None = Query(None),
    sex: str | None = Query(None),
    db: Session = Depends(get_db),
):
    img_path, male, chron, ref_age = _resolve_image_and_meta(image_id, db, sex=sex)
    try:
        xai = inference_service.extract_xai(img_path, male=male, chron_months=chron, run_id=run, ckpt_path=ckpt, reference_boneage=ref_age)
        return {
            "image_id": image_id,
            "img_size": xai["img_size"],
            "landmark_scheme": xai.get("landmark_scheme", "legacy13"),
            "display_index_base": xai.get("display_index_base", 0),
            "sex": xai["sex"],
            "reference_bone_age_months": xai["reference_bone_age_months"],
            "predicted_bone_age_months": xai["predicted_bone_age_months"],
            "uncertainty_std_months": xai["uncertainty_std_months"],
            "clahe_b64": xai["clahe_b64"],
            "nodes": xai["nodes"],
            "edges": xai["edges"],
            "gat_attention": xai["gat_attention"],
            "film": xai["film"],
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
