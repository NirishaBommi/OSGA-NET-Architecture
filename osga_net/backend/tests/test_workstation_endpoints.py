from __future__ import annotations
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.training_service import training_manager
from osga.validation import DatasetValidator
from scripts.xlsx_export import save_xlsx


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _first_sample_id(client: TestClient) -> str:
    r = client.get("/api/dataset/samples?split=test&limit=1")
    assert r.status_code == 200
    data = r.json()
    assert data["total"] > 0 and len(data["samples"]) == 1
    return str(data["samples"][0]["id"])


def test_overview_and_system_resources(client: TestClient):
    r = client.get("/api/dashboard/overview")
    assert r.status_code == 200
    body = r.json()
    assert body["project_name"] == "OSGA-Net"
    assert body["dataset_name"] == "RSNA Pediatric Bone Age"
    assert body["dataset"]["splits"]["train"]["count"] == 10214
    assert body["dataset"]["splits"]["val"]["count"] == 1262
    assert body["dataset"]["splits"]["test"]["count"] == 1135
    assert "resources" in body and "torch_version" in body["resources"]

    r2 = client.get("/api/system/resources")
    assert r2.status_code == 200
    assert "ram_total_mb" in r2.json()


def test_dataset_explorer_and_fast_validation(client: TestClient):
    v = DatasetValidator(splits_csv_path=Path("data/splits.csv"))
    rep = v.validate_splits(deep_decode=False)
    assert rep["valid"] is True
    assert rep["integrity_checks"]["missing_images"] == 0

    r_sum = client.get("/api/dataset/summary")
    assert r_sum.status_code == 200
    s = r_sum.json()
    assert s["total_samples"] == 12611
    assert s["raw_test_info"]["count"] == 200
    assert s["raw_test_info"]["male_count"] == 100
    assert s["raw_test_info"]["female_count"] == 100
    assert s["raw_test_info"]["images_present"] == 200
    assert len(s.get("age_histogram", [])) > 0

    r_samp = client.get("/api/dataset/samples?split=test&sex=M&limit=5")
    assert r_samp.status_code == 200
    samp_data = r_samp.json()
    assert samp_data["total"] == 615
    assert len(samp_data["samples"]) == 5

    sid = str(samp_data["samples"][0]["id"])
    for mode in ("raw", "clahe"):
        img_resp = client.get(f"/api/dataset/image/{sid}?mode={mode}")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"
        assert img_resp.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_architecture_and_xai_endpoints(client: TestClient):
    r_arch = client.get("/api/architecture")
    assert r_arch.status_code == 200
    arch = r_arch.json()
    assert arch["num_nodes"] == 13
    assert arch["num_edges"] == 20
    assert len(arch["layers"]) == 6

    sid = _first_sample_id(client)
    r_lm = client.get(f"/api/landmarks/{sid}?run=ablation_osga_full")
    assert r_lm.status_code == 200
    lm = r_lm.json()
    assert lm["heatmap_shape"] == [13, 48, 48]
    assert len(lm["nodes"]) == 13
    assert len(lm["heatmap_channels"]) == 13
    assert isinstance(lm["clahe_b64"], str) and len(lm["clahe_b64"]) > 20
    assert isinstance(lm["orig_b64"], str) and len(lm["orig_b64"]) > 20
    assert "quality_control" in lm and "transform_meta" in lm
    assert lm["ground_truth_available"] is False
    assert all("x_orig_px" in n and "color" in n and "spatial_std_norm" in n for n in lm["nodes"])

    r_lval = client.get("/api/landmarks/validate?run=ablation_osga_full&split=val&max_samples=3")
    assert r_lval.status_code == 200
    lv = r_lval.json()
    assert lv["anatomical_accuracy_established"] is False
    assert lv["images_inspected"] == 3
    assert "quality_control_summary" in lv

    r_ga = client.get(f"/api/graph-attention/{sid}?run=ablation_osga_full")
    assert r_ga.status_code == 200
    ga = r_ga.json()
    assert len(ga["gat_attention"]) == 2
    assert len(ga["gat_attention"][0]) == 4  # 4 heads in layer 1
    assert len(ga["gat_attention"][0][0]) == 13  # 13x13 adjacency
    assert ga["film"] is not None
    assert len(ga["film"]["gamma_node_mean"]) == 13
    assert len(ga["film"]["beta_node_mean"]) == 13
    assert "sex_comparison" in ga["film"]


def test_predict_sample_and_missing_checkpoint_503(client: TestClient):
    sid = _first_sample_id(client)
    r_ok = client.post(
        "/api/predict",
        data={"sample_id": sid, "run_id": "ablation_osga_full"},
    )
    assert r_ok.status_code == 200
    res = r_ok.json()
    assert res["result_source"] == "real_inference"
    assert res["prediction"]["bone_age_months"] > 0
    assert len(res["prediction"]["probability_distribution"]) == 228
    assert len(res["uncertainty"]["central_90_mass_interval_months"]) == 2
    assert len(res["landmarks"]) == 13

    r_hist = client.get("/api/predict/history?limit=5")
    assert r_hist.status_code == 200
    assert r_hist.json()["total"] >= 1

    r_503 = client.post(
        "/api/predict",
        data={"sample_id": sid, "ckpt_path": "runs/nonexistent_run/missing.pt"},
    )
    assert r_503.status_code == 503


def test_evaluation_subgroup_uncertainty_baselines_bootstrap(client: TestClient):
    r_eval = client.get("/api/evaluation/metrics?split=test&run=ablation_osga_full")
    assert r_eval.status_code == 200
    ev = r_eval.json()
    assert ev["available"] is True
    assert ev["overall"]["n"] == 1135
    assert 0.9 < ev["overall"]["r2"] < 1.0
    assert ev["overall"]["min_ae"] >= 0.0 and ev["overall"]["max_ae"] > ev["overall"]["mae"]
    assert ev["total_params"] > 20_000_000 and ev["inference_ms_per_image"] > 0
    assert "development split" in ev["split_protocol"]

    r_preds = client.get("/api/evaluation/predictions?split=test&run=ablation_osga_full&limit=10")
    assert r_preds.status_code == 200
    assert len(r_preds.json()["predictions"]) == 10

    r_sub = client.get("/api/subgroup/analysis?split=test&run=ablation_osga_full")
    assert r_sub.status_code == 200
    subs = r_sub.json()["subgroups"]
    for k in ("male", "female", "younger_female", "older_female", "younger_male", "older_male"):
        assert k in subs

    r_unc = client.get("/api/uncertainty/calibration?split=test&run=ablation_osga_full")
    assert r_unc.status_code == 200
    ic = r_unc.json()["interval_calibration"]
    assert ic["available"] is True
    assert {lvl["expected_pct"] for lvl in ic["levels"]} == {50.0, 80.0, 90.0, 95.0}

    r_ab = client.get("/api/ablation/results?split=test")
    assert r_ab.status_code == 200
    assert len(r_ab.json()["ablations"]) >= 5
    assert 0.9 < r_ab.json()["ablations"][0]["r2"] < 1.0

    r_base = client.get("/api/baselines/comparison?split=test")
    assert r_base.status_code == 200
    assert len(r_base.json()["controlled_baselines"]) == 7

    r_boot = client.post(
        "/api/statistics/bootstrap",
        json={"run_a": "ablation_osga_full", "run_b": "base_effnet_concat", "split": "test", "n_resamples": 200, "seed": 42},
    )
    assert r_boot.status_code == 200
    b = r_boot.json()
    assert b["available"] is True
    assert b["n_samples"] == 1135
    assert len(b["ci95"]) == 2


def test_training_stage1_stage2_logs_checkpoints_and_ws(client: TestClient, monkeypatch):
    calls: list[dict] = []

    def fake_start(**kwargs):
        calls.append(kwargs)
        return {"status": "started", "run_id": kwargs.get("run_id"), "epochs1": kwargs.get("epochs1"), "epochs2": kwargs.get("epochs2")}

    monkeypatch.setattr(training_manager, "start_training", fake_start)

    r1 = client.post("/api/training/stage1/start", json={"run_id": "t_s1", "epochs1": 2})
    assert r1.status_code == 200
    assert r1.json()["epochs1"] == 2 and r1.json()["epochs2"] == 0
    assert calls[0]["heat_mode"] == "multiscale" and calls[0]["landmark_scheme"] == "rus13"

    r2 = client.post("/api/training/stage2/start", json={"run_id": "t_s2", "epochs2": 3})
    assert r2.status_code == 200
    assert r2.json()["epochs1"] == 0 and r2.json()["epochs2"] == 3
    assert len(calls) == 2

    r_logs = client.get("/api/training/logs?run=ablation_osga_full&tail=20")
    assert r_logs.status_code == 200
    assert isinstance(r_logs.json()["logs"], list)

    r_ckpt = client.get("/api/checkpoints")
    assert r_ckpt.status_code == 200
    assert len(r_ckpt.json()["checkpoints"]) >= 1

    r_exp = client.get("/api/experiments")
    assert r_exp.status_code == 200
    assert len(r_exp.json()["experiments"]) >= 1

    with client.websocket_connect("/ws/training") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "init"
        assert "status" in msg and "logs" in msg


def test_xlsx_export_valid_zip(tmp_path: Path):
    out_xlsx = tmp_path / "test_tables.xlsx"
    save_xlsx(
        [("Table_1", [["Split", "Count"], ["train", 10214]]), ("Table_2", [["Model", "MAE"], ["OSGA-Net", 6.45]])],
        out_xlsx,
    )
    assert out_xlsx.is_file()
    with zipfile.ZipFile(out_xlsx, "r") as zf:
        names = set(zf.namelist())
        assert "[Content_Types].xml" in names
        assert "xl/workbook.xml" in names
        assert "xl/worksheets/sheet1.xml" in names
        assert "xl/worksheets/sheet2.xml" in names
