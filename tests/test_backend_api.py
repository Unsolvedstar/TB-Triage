import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as main
import src.infer as infer_mod


@pytest.fixture
def client(tiny_model_dir, monkeypatch):
    monkeypatch.setattr(infer_mod, "CKPT_DIR", tiny_model_dir)
    monkeypatch.setattr(main, "FEEDBACK_DB", tiny_model_dir / "feedback.db")
    monkeypatch.setattr(main, "load_ood_stats", lambda: None)
    main._state.clear()
    with TestClient(main.app) as c:
        yield c
    main._state.clear()


def _png(seed):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (128, 128), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_triage_returns_quality_fields(client):
    r = client.post("/api/triage", files=[("files", ("a.png", _png(1), "image/png"))])
    assert r.status_code == 200
    row = r.json()[0]
    assert row["site_calibrated"] is False
    assert isinstance(row["quality_warnings"], list)
    assert isinstance(row["borderline"], bool)


def test_recalibrate_rejects_too_few_and_resets(client):
    files = [("tb_files", ("t.png", _png(1), "image/png")),
             ("normal_files", ("n.png", _png(2), "image/png"))]
    assert client.post("/api/recalibrate", files=files).status_code == 400


def test_recalibrate_applies_site_threshold(client):
    files = [("tb_files", (f"t{i}.png", _png(i), "image/png")) for i in range(20)]
    files += [("normal_files", (f"n{i}.png", _png(100 + i), "image/png")) for i in range(20)]
    r = client.post("/api/recalibrate", files=files)
    assert r.status_code == 200
    info = client.get("/api/model-info").json()
    assert info["site_calibration"]["threshold"] == r.json()["threshold"]
    assert client.post("/api/triage", files=[("files", ("a.png", _png(1), "image/png"))]).json()[0]["site_calibrated"]
    client.delete("/api/recalibrate")
    assert client.get("/api/model-info").json()["site_calibration"] is None


def test_demo_cases_endpoint_is_safe(client):
    assert client.get("/api/demo-cases").status_code == 200
    assert client.get("/api/demo-cases/9999/image").status_code == 404


def test_feedback_unknown_scan_404(client):
    assert client.post("/api/feedback", json={"scan_id": 999, "label": 1}).status_code == 404


def test_feedback_loop_learns_threshold(client):
    ids = []
    for i in range(40):
        r = client.post("/api/triage", files=[("files", (f"f{i}.png", _png(i), "image/png"))])
        ids.append(r.json()[0]["scan_id"])
    assert client.get("/api/model-info").json()["threshold_source"] == "default"
    for n, sid in enumerate(ids):
        assert client.post("/api/feedback", json={"scan_id": sid, "label": n % 2}).status_code == 204
    info = client.get("/api/model-info").json()
    assert info["threshold_source"] == "learned"
    assert info["learned_calibration"]["n_tb"] == 20
    ins = client.get("/api/insights").json()
    assert ins["n_scans"] == 40 and ins["agreement"]["n_labeled"] == 40


def test_log_false_skips_store(client):
    r = client.post("/api/triage?log=false", files=[("files", ("a.png", _png(1), "image/png"))])
    assert r.json()[0]["scan_id"] is None
    assert client.get("/api/insights").json()["n_scans"] == 0


def test_api_routes_not_shadowed_by_static_frontend(client):
    assert client.get("/api/model-info").status_code == 200
