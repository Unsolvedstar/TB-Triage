import csv
import io
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as main
import src.infer as infer_mod


def _no_seg_model(*_a, **_k):
    raise FileNotFoundError("no segmentation model in tests")


@pytest.fixture
def client(tiny_model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(infer_mod, "CKPT_DIR", tiny_model_dir)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(main, "MODEL_CARD", tmp_path / "model_card.json")
    monkeypatch.setattr(main, "PREVIOUS_CARD", tmp_path / "previous_model_card.json")
    monkeypatch.setattr(main, "WORKER_ENABLED", False)
    monkeypatch.setattr(main, "load_ood_stats", lambda: None)
    monkeypatch.setattr(main, "load_lung_check", lambda model: None)
    monkeypatch.setattr(main, "load_segmentation_model", _no_seg_model)
    main._state.clear()
    with TestClient(main.app, base_url="http://localhost") as c:
        yield c
    main._state.clear()


def _png(seed, size=128):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (size, size), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


# ---- legacy single-shot API -------------------------------------------------
def test_triage_returns_quality_fields(client):
    r = client.post("/api/triage", files=[("files", ("a.png", _png(1), "image/png"))])
    assert r.status_code == 200
    row = r.json()[0]
    assert row["site_calibrated"] is False
    assert isinstance(row["quality_warnings"], list)
    assert isinstance(row["borderline"], bool)
    assert row["overlay_image"].startswith("data:image/png;base64,")


def test_recalibrate_rejects_too_few_and_resets(client):
    files = [("tb_files", ("t.png", _png(1), "image/png")),
             ("normal_files", ("n.png", _png(2), "image/png"))]
    assert client.post("/api/recalibrate", files=files).status_code == 400


def _calibration_files():
    files = [("tb_files", (f"t{i}.png", _png(i), "image/png")) for i in range(20)]
    files += [("normal_files", (f"n{i}.png", _png(100 + i), "image/png")) for i in range(20)]
    return files


def _suggestions(client):
    return {s["source"]: s for s in client.get("/api/insights").json()["suggestions"]}


def _accept(client, suggestion, by=None):
    return client.put("/api/threshold", json={"source": suggestion["source"], "threshold": suggestion["threshold"], "accepted_by": by})


def _in_use(client):
    info = client.get("/api/model-info").json()
    return info["active_threshold"], info["threshold_source"]


def test_uploaded_films_suggest_a_threshold_and_a_person_accepts_it(client):
    r = client.post("/api/recalibrate", files=[*_calibration_files(), ("tb_files", ("broken.png", b"no picture", "image/png"))])
    suggestion = r.json()
    assert r.status_code == 200 and suggestion["skipped"] == 1 and suggestion["n_tb"] == suggestion["n_normal"] == 20
    assert _in_use(client) == (0.5, "default")  # nothing has changed yet
    assert _suggestions(client)["site"]["threshold"] == suggestion["threshold"]

    assert _accept(client, suggestion, "dr k").status_code == 204
    assert _in_use(client) == (suggestion["threshold"], "site") and _suggestions(client) == {}
    assert client.get("/api/model-info").json()["site_calibration"]["accepted_by"] == "dr k"
    assert client.post("/api/triage", files=[("files", ("a.png", _png(1), "image/png"))]).json()[0]["site_calibrated"]

    client.delete("/api/threshold")
    assert _in_use(client) == (0.5, "default") and client.get("/api/model-info").json()["site_calibration"] is None


def test_discarded_suggestion_can_no_longer_be_accepted(client):
    suggestion = client.post("/api/recalibrate", files=_calibration_files()).json()
    assert client.delete("/api/recalibrate").status_code == 204
    assert _suggestions(client) == {} and _accept(client, suggestion).status_code == 409
    assert _in_use(client) == (0.5, "default")


def test_open_suggestion_and_accepted_threshold_survive_a_restart(client):
    threshold = client.post("/api/recalibrate", files=_calibration_files()).json()["threshold"]
    main._state.clear()
    with TestClient(main.app, base_url="http://localhost") as again:
        assert _in_use(again) == (0.5, "default")
        assert _accept(again, _suggestions(again)["site"]).status_code == 204
    main._state.clear()
    with TestClient(main.app, base_url="http://localhost") as again:
        assert _in_use(again) == (threshold, "site")


def test_demo_cases_endpoint_is_safe(client):
    assert client.get("/api/demo-cases").status_code == 200
    assert client.get("/api/demo-cases/9999/image").status_code == 404


def test_feedback_unknown_scan_404(client):
    assert client.post("/api/feedback", json={"scan_id": 999, "label": 1}).status_code == 404


def test_feedback_reaches_the_insights(client):
    ids = [client.post("/api/triage", files=[("files", (f"f{i}.png", _png(i), "image/png"))]).json()[0]["scan_id"] for i in range(4)]
    for n, sid in enumerate(ids):
        assert client.post("/api/feedback", json={"scan_id": sid, "label": n % 2}).status_code == 204
    ins = client.get("/api/insights").json()
    assert ins["n_scans"] == 4 and ins["agreement"]["n_labeled"] == 4 and ins["labeled"] == {"tb": 2, "not_tb": 2}


def _scored(p, label=None):
    """A film in the worklist with this score, signed off if there is a label."""
    store = main._state["store"]
    case_id = store.create("f.png", "png")
    store.complete(case_id, p, 0.5, None, None, [], main._model_version())
    if label is not None:
        store.set_review(case_id, label)
    return case_id


def test_confirmed_cases_suggest_a_threshold_but_never_change_it(client):
    for i in range(20):
        _scored(0.02 * i, 0)
    for i in range(1, 20):
        _scored(0.3 + 0.03 * i, 1)
    waiting = _scored(0.45)
    assert _suggestions(client) == {} and client.get("/api/insights").json()["needed"] == {"tb": 20, "not_tb": 20}

    _scored(0.3, 1)
    suggestion = _suggestions(client)["learned"]
    assert suggestion["threshold"] == pytest.approx(0.3956, abs=1e-4)  # half-way from 0.5 to 0.3 in log-odds
    assert suggestion["now"]["sensitivity"] == 13 / 20 and suggestion["sensitivity"] == 16 / 20
    assert suggestion["waiting"] == {"films": 1, "flagged_now": 0, "flagged": 1}
    assert _in_use(client) == (0.5, "default") and not client.get(f"/api/cases/{waiting}").json()["flagged"]

    _scored(0.2, 1)  # another outcome comes in before anybody accepts: the number they saw is out of date
    assert _accept(client, suggestion).status_code == 409 and _in_use(client) == (0.5, "default")
    newer = _suggestions(client)["learned"]
    assert _accept(client, newer).status_code == 204
    assert _in_use(client) == (newer["threshold"], "learned") and client.get(f"/api/cases/{waiting}").json()["flagged"]
    assert client.post("/api/triage?log=false", files=[("files", ("a.png", _png(1), "image/png"))]).json()[0]["site_calibrated"]

    _scored(0.1, 1)  # later outcomes suggest again, still from the model's own threshold, and change nothing
    assert _suggestions(client)["learned"]["threshold"] == pytest.approx(0.25, abs=1e-4)
    assert _in_use(client) == (newer["threshold"], "learned")


def test_cases_go_on_with_the_share_of_tb_the_site_chose(client):
    main._state["settings"]["site_calibration"] = {"threshold": 0.1, "target_sensitivity": 0.97, "model_version": main._model_version()}
    assert _in_use(client) == (0.1, "site")  # as saved before suggestions existed
    assert client.get("/api/insights").json()["needed"] == {"tb": 33, "not_tb": 20}
    for i in range(33):
        assert _suggestions(client) == {}
        _scored(0.5, 0)
        _scored(0.5, 1)
    assert _suggestions(client)["learned"]["target_sensitivity"] == 0.97


def test_log_false_skips_store(client):
    r = client.post("/api/triage?log=false", files=[("files", ("a.png", _png(1), "image/png"))])
    assert r.json()[0]["scan_id"] is None
    assert client.get("/api/insights").json()["n_scans"] == 0


def test_api_routes_not_shadowed_by_static_frontend(client):
    assert client.get("/api/model-info").status_code == 200


# ---- worklist ---------------------------------------------------------------
def _upload(client, *names):
    files = [("files", (n, _png(i), "image/png")) for i, n in enumerate(names)]
    return client.post("/api/cases", files=files).json()


def test_upload_queues_then_worker_scores(client):
    out = _upload(client, "a.png", "b.png")
    assert [c["status"] for c in out["created"]] == ["queued", "queued"]
    assert main.process_pending() == 2

    listing = client.get("/api/cases").json()
    assert listing["counts"]["done"] == 2
    case = listing["cases"][0]
    assert 0.0 <= case["probability"] <= 1.0
    assert case["flagged"] == (case["probability"] >= listing["threshold"])
    for kind in ("original", "heatmap", "model_input"):
        r = client.get(f"/api/cases/{case['id']}/image/{kind}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    heat = Image.open(io.BytesIO(client.get(f"/api/cases/{case['id']}/image/heatmap").content))
    assert heat.mode == "RGBA" and heat.size == (case["width"], case["height"])


def test_unreadable_upload_is_rejected_not_queued(client):
    r = client.post("/api/cases", files=[("files", ("notes.txt", b"hello", "text/plain"))]).json()
    assert r["created"] == [] and r["rejected"][0]["filename"] == "notes.txt"


def test_review_set_and_clear(client):
    case_id = _upload(client, "a.png")["created"][0]["id"]
    main.process_pending()
    r = client.put(f"/api/cases/{case_id}/review", json={"label": 1, "note": "RUL cavity", "reviewer": "dr k"})
    assert r.status_code == 200
    body = r.json()
    assert body["review_label"] == 1 and body["review_note"] == "RUL cavity" and body["reviewed_at"]
    assert client.get("/api/insights").json()["labeled"] == {"tb": 1, "not_tb": 0}
    cleared = client.put(f"/api/cases/{case_id}/review", json={"label": None}).json()
    assert cleared["review_label"] is None and cleared["reviewed_at"] is None
    assert client.put("/api/cases/999/review", json={"label": 1}).status_code == 404
    assert client.put(f"/api/cases/{case_id}/review", json={"label": 5}).status_code == 400


def test_failed_scoring_marks_case_error(client, monkeypatch):
    case_id = _upload(client, "a.png")["created"][0]["id"]
    monkeypatch.setattr(main, "analyze_image", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    main.process_pending()
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "error" and "boom" in case["error"]


def test_delete_case_and_export(client):
    ids = [c["id"] for c in _upload(client, "a.png", "b.png")["created"]]
    main.process_pending()
    csv_text = client.get("/api/cases/export.csv").text
    assert csv_text.startswith("case_id,") and len(csv_text.strip().splitlines()) == 3
    assert client.delete(f"/api/cases/{ids[0]}").status_code == 204
    assert client.get(f"/api/cases/{ids[0]}").status_code == 404
    assert client.delete(f"/api/cases/{ids[0]}").status_code == 404


def test_rescore_requeues_and_keeps_review(client):
    case_id = _upload(client, "a.png")["created"][0]["id"]
    main.process_pending()
    client.put(f"/api/cases/{case_id}/review", json={"label": 0})
    assert client.post("/api/cases/rescore").json()["requeued"] == 1
    assert client.get(f"/api/cases/{case_id}").json()["status"] == "queued"
    main.process_pending()
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "done" and case["review_label"] == 0


def test_sample_films_are_excluded_from_learning(client, tmp_path, monkeypatch):
    img_dir = tmp_path / "demo"
    img_dir.mkdir()
    rows = []
    for i, label in enumerate([1, 1, 0, 0]):
        p = img_dir / f"d{i}.png"
        p.write_bytes(_png(i))
        rows.append({"filepath": str(p), "label": label, "label_name": "Tuberculosis" if label else "Normal"})
    manifest = tmp_path / "demo.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    monkeypatch.setattr(main, "DEMO_MANIFEST", manifest)
    main._state.pop("demo", None)

    created = client.post("/api/cases/samples").json()["created"]
    assert len(created) == 4 and all(c["is_sample"] for c in created)
    main.process_pending()
    client.put(f"/api/cases/{created[0]['id']}/review", json={"label": 1})
    ins = client.get("/api/insights").json()
    assert ins["n_scans"] == 0 and ins["labeled"] == {"tb": 0, "not_tb": 0}
    assert client.delete("/api/cases/samples").json()["deleted"] == 4
    assert client.get("/api/cases").json()["cases"] == []


def test_dicom_upload_carries_metadata(client):
    pytest.importorskip("pydicom")
    from tests.test_image_io import make_dicom_bytes

    out = client.post("/api/cases", files=[("files", ("study.dcm", make_dicom_bytes(), "application/dicom"))]).json()
    case = out["created"][0]
    assert case["source_format"] == "dicom"
    assert case["patient_id"] == "PID-0042" and case["accession"] == "ACC-7"
    main.process_pending()
    assert client.get(f"/api/cases/{case['id']}").json()["status"] == "done"


def test_health_and_model_card(client, tmp_path):
    assert client.get("/api/health").json()["model_loaded"] is True
    assert client.get("/api/model-card").json()["evaluation"] is None
    (tmp_path / "model_card.json").write_text(
        '{"internal_test": {"n": 10}, "pakistan": {"n": 3008, "auc": 0.95, "auc_ci95": [0.94, 0.96]}}')
    ext = client.get("/api/model-info").json()["external_validation"]
    assert ext == {"pakistan": {"n": 3008, "auc": 0.95, "auc_ci95": [0.94, 0.96]}}


# ---- second check: lung changes ----------------------------------------------
LUNG_CHECK = {"weights": np.zeros(512), "intercept": 0.0, "cut_off": 0.5, "network": "x", "tb_model": "v-test",
              "trained_on": "10 films", "results": [{"group": "covid", "films": 5, "flagged": 2, "labelled": 3}]}


def _csv(client):
    return pd.read_csv(io.StringIO(client.get("/api/cases/export.csv").text), dtype=str, keep_default_na=False).iloc[0]


def test_lung_changes_label_never_touches_the_tb_flag(client):
    case_id = _upload(client, "a.png")["created"][0]["id"]
    main.process_pending()
    before = client.get(f"/api/cases/{case_id}").json()
    assert before["lung_changes"] is None and client.get("/api/model-info").json()["lung_check_enabled"] is False

    main._state["lung_check"] = LUNG_CHECK  # says "lung changes" about every film
    client.post("/api/cases/rescore")
    assert client.get(f"/api/cases/{case_id}").json()["lung_changes"] is None  # not while it waits
    main.process_pending()

    p = before["probability"]
    for threshold, flagged, label, exported in ((p + 0.01, False, True, "True"), (p, True, None, "")):
        main._state["config"] = {**main._state["config"], "triage_threshold": threshold}
        case = client.get(f"/api/cases/{case_id}").json()
        assert (case["probability"], case["flagged"], case["lung_changes"]) == (p, flagged, label)
        assert _csv(client)["lung_changes"] == exported
        scan = client.post("/api/triage?log=false", files=[("files", ("a.png", _png(0), "image/png"))]).json()[0]
        assert (scan["tb_probability"], scan["flagged_for_priority_review"], scan["lung_changes"]) == (p, flagged, label)


def test_film_that_looks_healthy_gets_no_label(client):
    main._state["lung_check"] = {**LUNG_CHECK, "intercept": -1.0}
    main._state["config"] = {**main._state["config"], "triage_threshold": 1.1}
    case_id = _upload(client, "a.png")["created"][0]["id"]
    main.process_pending()
    assert client.get(f"/api/cases/{case_id}").json()["lung_changes"] is False and _csv(client)["lung_changes"] == "False"


def test_model_card_describes_the_second_check_without_its_weights(client):
    assert client.get("/api/model-card").json()["lung_check"] is None
    main._state["lung_check"] = LUNG_CHECK
    assert client.get("/api/model-card").json()["lung_check"] == {k: LUNG_CHECK[k] for k in ("tb_model", "trained_on", "results")}
    assert client.get("/api/model-info").json()["lung_check_enabled"] is True


# ---- thresholds belong to the model that produced the scores -----------------
def _swap_model_version(version):
    main._state["config"] = {**main._state["config"], "version": version}


def test_cases_only_suggest_with_the_current_models_scores(client):
    for i in range(40):
        sid = client.post("/api/triage", files=[("files", (f"f{i}.png", _png(i), "image/png"))]).json()[0]["scan_id"]
        client.post("/api/feedback", json={"scan_id": sid, "label": i % 2})
    assert _suggestions(client)["learned"]["n_tb"] == 20

    _swap_model_version("v-next")  # a new model is deployed; the 40 reviews were scored by the old one
    assert _suggestions(client) == {}
    assert client.get("/api/insights").json()["labeled"] == {"tb": 0, "not_tb": 0}

    assert client.post("/api/cases/rescore").json()["requeued"] == 40  # re-scoring brings the reviews back
    main.process_pending()
    assert _suggestions(client)["learned"]["n_tb"] == 20


def test_threshold_accepted_for_another_model_is_paused(client):
    _accept(client, client.post("/api/recalibrate", files=_calibration_files()).json())
    client.post("/api/recalibrate", files=_calibration_files())  # and another suggestion is still open
    assert _in_use(client)[1] == "site"

    _swap_model_version("v-next")
    info = client.get("/api/model-info").json()
    assert info["threshold_source"] == "default"
    assert info["site_calibration"] is None and _suggestions(client) == {}
    assert info["stale_site_calibration"]["model_version"] != "v-next"

    _accept(client, client.post("/api/recalibrate", files=_calibration_files()).json())  # films scored by the new model
    info = client.get("/api/model-info").json()
    assert info["threshold_source"] == "site" and info["stale_site_calibration"] is None


# ---- security: the app has no login ------------------------------------------
def test_only_answers_to_its_own_names(client, monkeypatch):
    """A website can point a name of its own at this computer and so read what the app answers."""
    for host in ("attacker.example", "attacker.example:8000", "localhost.attacker.example", "", "[::1"):
        r = client.get("/api/cases", headers={"Host": host})
        assert r.status_code == 400 and "cases" not in r.json()
    for host in ("localhost:8000", "127.0.0.1:8000", "[::1]:8000"):
        assert client.get("/api/cases", headers={"Host": host}).status_code == 200
    monkeypatch.setattr(main, "SITE_NAMES", {"triage.clinic.local"})
    assert client.get("/api/cases", headers={"Host": "triage.clinic.local"}).status_code == 200


def test_other_websites_cannot_change_anything(client, monkeypatch):
    case_id = _upload(client, "a.png")["created"][0]["id"]
    before = client.get("/api/model-info").json()["active_threshold"], client.get("/api/cases").json()
    for origin in ("https://attacker.example", "null", "http://localhost:5173"):  # the last is another program on this computer
        sender = {"Origin": origin}
        answers = [client.post("/api/recalibrate", files=_calibration_files(), headers=sender),
                   client.put("/api/threshold", json={"source": "learned", "threshold": 0.9}, headers=sender),
                   client.delete("/api/threshold", headers=sender),
                   client.post("/api/cases", files=[("files", ("b.png", _png(1), "image/png"))], headers=sender),
                   client.put(f"/api/cases/{case_id}/review", json={"label": 0}, headers=sender),
                   client.delete(f"/api/cases/{case_id}", headers=sender)]
        assert [r.status_code for r in answers] == [403] * 6
    assert before == (client.get("/api/model-info").json()["active_threshold"], client.get("/api/cases").json())


def test_the_apps_own_pages_can_make_changes(client, monkeypatch):
    def rescore(host, origin):
        return client.post("/api/cases/rescore", headers={"Host": host, "Origin": origin}).status_code

    assert rescore("localhost:8000", "http://localhost:8000") == 200
    assert rescore("localhost:5173", "http://localhost:5173") == 200  # npm run dev (frontend/vite.config.ts)
    assert rescore("localhost:8000", "https://triage.clinic.local") == 403
    monkeypatch.setattr(main, "SITE_NAMES", {"triage.clinic.local"})  # behind a proxy
    assert rescore("localhost:8000", "https://triage.clinic.local") == 200
    assert rescore("triage.clinic.local", "https://triage.clinic.local") == 200


def test_answers_stay_out_of_other_websites_and_the_browser_cache(client):
    case_id = _upload(client, "a.png")["created"][0]["id"]
    for path in ("/api/cases", f"/api/cases/{case_id}/image/original", "/api/cases/export.csv"):
        r = client.get(path, headers={"Origin": "http://localhost:5173"})
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
        assert "access-control-allow-origin" not in r.headers
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
        assert r.headers["cross-origin-resource-policy"] == "same-origin" and r.headers["x-content-type-options"] == "nosniff"
    assert client.get("/docs").status_code == 404  # would run scripts from an outside server


def test_one_bad_film_does_not_lose_the_others(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 50_000)
    huge = io.BytesIO()
    Image.new("1", (10_000, 9_000)).save(huge, format="PNG")  # 90 million pixels in a small file
    films = {"a.png": _png(1), "huge.png": huge.getvalue(), "heavy.png": _png(2, size=300), "b.png": _png(3)}
    out = client.post("/api/cases", files=[("files", (n, raw, "image/png")) for n, raw in films.items()]).json()
    assert [c["filename"] for c in out["created"]] == ["a.png", "b.png"]
    reasons = {r["filename"]: r["error"] for r in out["rejected"]}
    assert "Too large for a chest film" in reasons["huge.png"] and "Larger than" in reasons["heavy.png"]


def test_export_holds_no_spreadsheet_formulas(client):
    case_id = _upload(client, '=HYPERLINK("https://attacker.example","open").png', "film;=1+1.png", "+27.png", "plain-name.png")["created"][0]["id"]
    client.put(f"/api/cases/{case_id}/review", json={"label": 1, "note": "@SUM(A1), -ve smear", "reviewer": "-dr k"})
    rows = list(csv.reader(io.StringIO(client.get("/api/cases/export.csv").text)))
    cells = [cell for row in rows for value in row for cell in value.replace(",", ";").split(";")]
    assert not [c for c in cells if c.strip().startswith(("=", "+", "-", "@"))]
    assert [row[2] for row in rows[1:]] == ["'=HYPERLINK(%22https://attacker.example%22,%22open%22).png", "film;'=1+1.png", "'+27.png", "plain-name.png"]


@pytest.mark.parametrize("path, fields", [("/api/cases", ["files"]), ("/api/triage", ["files"]),
                                          ("/api/recalibrate", ["tb_files", "normal_files"])])
def test_app_keeps_answering_while_films_are_opened(client, monkeypatch, path, fields):
    opening, go_on, load_film = threading.Event(), threading.Event(), main.load_film

    def slow(raw, name):
        opening.set()
        go_on.wait(20)
        return load_film(raw, name)

    monkeypatch.setattr(main, "load_film", slow)
    with ThreadPoolExecutor() as pool:
        films = pool.submit(client.post, path, files=[(f, ("a.png", _png(1), "image/png")) for f in fields])
        assert opening.wait(10)
        try:
            assert pool.submit(client.get, "/api/health").result(timeout=5).status_code == 200
        finally:
            go_on.set()
        assert films.result(timeout=20).status_code in (200, 400)  # 400: one film of each kind is too few to calibrate


def test_film_that_could_not_be_scored_can_still_be_signed_off(client, monkeypatch):
    _upload(client, "a.png")
    monkeypatch.setattr(main, "_analyze", lambda pil: 1 / 0)
    main.process_pending()
    row = _csv(client)
    assert row["flagged"] == "" and row["tb_probability"] == ""  # unknown, which is not the same as "not flagged"
    case = client.put("/api/cases/1/review", json={"label": 1, "note": "read without a score"}).json()
    assert case["status"] == "error" and case["review_label"] == 1
    assert client.get("/api/insights").json()["labeled"] == {"tb": 0, "not_tb": 0}  # there is no score to count
