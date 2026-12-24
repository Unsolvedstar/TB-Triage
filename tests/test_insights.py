from datetime import datetime, timedelta

import pytest

from src.feedback_store import FeedbackStore
from src.insights import detect_drift, feedback_agreement, forecast_arrivals, learned_calibration


def test_store_roundtrip_and_overwrite(tmp_path):
    store = FeedbackStore(tmp_path / "f.db")
    sid = store.log_scan("a.png", 0.8, True)
    store.add_feedback(sid, 1)
    store.add_feedback(sid, 0)  # reviewer changes their mind
    assert store.labeled() == [(0, 0.8)]
    with pytest.raises(KeyError):
        store.add_feedback(999, 1)
    with pytest.raises(ValueError):
        store.add_feedback(sid, 2)


def test_learned_calibration_needs_enough_labels():
    assert learned_calibration([]) is None
    assert learned_calibration([(1, 0.9)] * 5 + [(0, 0.1)] * 5) is None
    out = learned_calibration([(1, 0.5 + i / 100) for i in range(20)] + [(0, i / 100) for i in range(20)])
    assert out["sensitivity"] >= 0.95


def test_feedback_agreement():
    out = feedback_agreement([(1, 0.9), (1, 0.2), (0, 0.1), (0, 0.8)], 0.5)
    assert out == {"n_labeled": 4, "sensitivity": 0.5, "specificity": 0.5}
    assert feedback_agreement([], 0.5) is None


def test_drift_detects_flag_rate_shift():
    stable = [{"flagged": i % 5 == 0} for i in range(100)]
    assert detect_drift(stable)["status"] == "stable"
    shifted = [{"flagged": i % 5 == 0} for i in range(50)] + [{"flagged": True} for _ in range(50)]
    assert detect_drift(shifted)["status"] == "drift"
    assert detect_drift(stable[:20])["status"] == "insufficient_data"


def test_forecast_uses_weekday_pattern():
    start = datetime(2026, 1, 5)  # a Monday
    scans = []
    for d in range(14):
        day = start + timedelta(days=d)
        n = 30 if day.weekday() == 0 else 10  # Mondays are busy
        scans += [{"ts": day.timestamp() + 3600} for _ in range(n)]
    out = forecast_arrivals(scans, today=datetime(2026, 1, 18))  # Sunday -> next day is Monday
    assert out["next_days"][0]["expected"] == 30
    assert out["next_days"][1]["expected"] == 10
    assert forecast_arrivals(scans[:5]) is None


def test_drift_at_a_fixed_threshold_ignores_threshold_changes():
    # Same score distribution throughout, but the threshold used at scoring time dropped halfway:
    # the recorded flags jump, yet re-flagging at one threshold shows the films did not change.
    scans = [{"ts": i, "probability": (i % 10) / 10, "flagged": (i % 10) / 10 >= (0.75 if i < 60 else 0.15)}
             for i in range(120)]
    assert detect_drift(scans)["status"] == "drift"
    fixed = detect_drift(scans, threshold=0.5)
    assert fixed["status"] == "stable"
    assert fixed["recent_flag_rate"] == fixed["baseline_flag_rate"] == 0.5
