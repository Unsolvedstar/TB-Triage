from datetime import datetime

import pytest

from src.insights import daily_volume, review_turnaround, score_histogram
from src.worklist import CaseStore


@pytest.fixture
def store(tmp_path):
    return CaseStore(tmp_path / "w.db", tmp_path / "cases")


def test_lifecycle_queue_claim_complete(store):
    a = store.create("a.png", "png", {"patient_id": "P1"}, ["low res"])
    b = store.create("b.png", "png")
    assert store.counts()["queued"] == 2
    first = store.claim_next()
    assert first["id"] == a and first["status"] == "processing" and first["patient_id"] == "P1"
    store.complete(a, 0.8, 0.5, False, 12.0, first["warnings"], "v-test")
    row = store.get(a)
    assert row["status"] == "done" and row["flagged_at_scoring"] is True and row["warnings"] == ["low res"]
    assert store.claim_next()["id"] == b
    store.fail(b, "boom")
    assert store.get(b)["status"] == "error"
    assert store.claim_next() is None


def test_worklist_from_before_the_second_check_keeps_its_cases(tmp_path):
    old = CaseStore(tmp_path / "w.db", tmp_path / "cases")
    case = old.create("a.png", "png")
    old.complete(case, 0.2, 0.5, False, 12.0, [], "v")
    with old._conn() as c:
        c.execute("ALTER TABLE cases DROP COLUMN lung_changes")

    store = CaseStore(tmp_path / "w.db", tmp_path / "cases")
    row = store.get(case)
    assert row["probability"] == 0.2 and row["lung_changes"] is None
    store.complete(case, 0.2, 0.5, False, 12.0, [], "v", True)
    assert CaseStore(tmp_path / "w.db", tmp_path / "cases").get(case)["lung_changes"] is True


def test_requeue_interrupted_and_rescore(store):
    a = store.create("a.png", "png")
    store.claim_next()
    assert store.requeue_interrupted() == 1 and store.get(a)["status"] == "queued"
    store.claim_next()
    store.complete(a, 0.2, 0.5, None, None, [], "v")
    store.set_review(a, 0)
    assert store.requeue_all_scored() == 1
    assert store.get(a)["status"] == "queued" and store.get(a)["review_label"] == 0


def test_learning_signals_exclude_samples_and_unscored(store):
    real = store.create("r.png", "png")
    sample = store.create("s.png", "png", is_sample=True)
    unscored = store.create("u.png", "png")
    for cid, p in ((real, 0.9), (sample, 0.1)):
        store.claim_next()
        store.complete(cid, p, 0.5, None, None, [], "v")
        store.set_review(cid, 1)
    store.set_review(unscored, 0)
    waiting = store.create("w.png", "png")
    assert store.waiting("v") == []
    store.complete(waiting, 0.4, 0.5, None, None, [], "v")
    assert store.waiting("v") == [0.4] and store.waiting("older") == []
    store.delete(waiting)
    assert store.labeled() == [(1, 0.9)]
    assert [s["probability"] for s in store.scans()] == [0.9]


def test_review_validation_and_delete(store, tmp_path):
    a = store.create("a.png", "png")
    with pytest.raises(ValueError):
        store.set_review(a, 3)
    with pytest.raises(KeyError):
        store.set_review(999, 1)
    store.set_review(a, 1, "note", "dr x")
    assert store.get(a)["reviewer"] == "dr x"
    store.set_review(a, None)
    assert store.get(a)["reviewed_at"] is None
    assert store.folder(a).exists()
    assert store.delete(a) and not store.folder(a).exists() and store.get(a) is None
    assert not store.delete(a)


def _case(created, p, reviewed=None, label=None, status="done", flagged=None):
    return {"created_at": created, "probability": p, "status": status, "reviewed_at": reviewed,
            "review_label": label, "flagged_at_scoring": flagged if flagged is not None else (p or 0) >= 0.5}


def test_daily_volume_histogram_and_turnaround():
    today = datetime(2026, 12, 21, 12)
    t = today.timestamp()
    cases = [
        _case(t - 3600 * 5, 0.9, reviewed=t - 3600 * 4, label=1),  # flagged, reviewed after 1 h
        _case(t - 3600 * 5, 0.2, reviewed=t - 3600 * 1, label=0),  # routine, reviewed after 4 h
        _case(t - 86400 * 2, 0.7),  # flagged, waiting
        _case(t - 86400 * 40, 0.1),  # outside window
        _case(t, None, status="queued"),
    ]
    vol = daily_volume(cases, days=7, today=today)
    assert len(vol) == 7 and vol[-1]["date"] == "2026-12-21"
    assert vol[-1]["received"] == 3 and vol[-1]["flagged"] == 1 and vol[-1]["reviewed"] == 2
    assert sum(v["received"] for v in vol) == 4

    hist = score_histogram(cases, bins=10)
    assert hist[9]["tb"] == 1 and hist[2]["not_tb"] == 1 and hist[7]["unreviewed"] == 1
    assert sum(b["tb"] + b["not_tb"] + b["unreviewed"] for b in hist) == 4

    ta = review_turnaround(cases, threshold=0.5)
    assert ta["median_hours_flagged"] == pytest.approx(1.0)
    assert ta["median_hours_unflagged"] == pytest.approx(4.0)
    assert ta["waiting_flagged"] == 1 and ta["waiting_unflagged"] == 1


def test_receiving_cases_are_not_claimed_until_queued(store):
    a = store.create("a.png", "png", status="receiving")
    assert store.claim_next() is None
    store.mark_queued(a)
    assert store.claim_next()["id"] == a


def test_restart_recovers_or_fails_half_received_cases(store):
    saved = store.create("saved.png", "png", status="receiving")
    store.image_path(saved, "original").write_bytes(b"png")
    lost = store.create("lost.png", "png", status="receiving")
    store.requeue_interrupted()
    assert store.get(saved)["status"] == "queued"
    assert store.get(lost)["status"] == "error"
