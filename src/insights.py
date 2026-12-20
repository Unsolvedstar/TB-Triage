"""
Learning-from-use analytics built on the feedback log.

Three pieces:
  * learned_calibration: re-tune the flag threshold from reviewer-confirmed cases
  * detect_drift: has the flag rate shifted away from its earlier baseline?
  * forecast_arrivals: expected films/day from the logged weekday pattern

Caveat that applies to all of it: only films a reviewer chose to confirm carry
labels, so the learned threshold inherits whatever bias is in what gets reviewed.
"""
from collections import defaultdict
from datetime import datetime, timedelta

from src.recalibrate import MIN_PER_CLASS, recalibrate_threshold

DRIFT_WINDOW = 50
DRIFT_MIN_PER_WINDOW = 30
DRIFT_ALERT_DELTA = 0.15
MIN_FORECAST_DAYS = 7


def learned_calibration(labeled, target_sensitivity: float = 0.95,
                        min_per_class: int = MIN_PER_CLASS) -> dict | None:
    """Threshold re-tuned on confirmed outcomes, or None until there are enough of both classes."""
    if not labeled:
        return None
    y_true = [label for label, _ in labeled]
    y_prob = [prob for _, prob in labeled]
    try:
        return recalibrate_threshold(y_true, y_prob, target_sensitivity, min_per_class)
    except ValueError:
        return None


def feedback_agreement(labeled, threshold: float) -> dict | None:
    """How the current flags line up with reviewer outcomes (sens/spec on confirmed cases)."""
    tb = [p for label, p in labeled if label == 1]
    normal = [p for label, p in labeled if label == 0]
    if not labeled:
        return None
    return {
        "n_labeled": len(labeled),
        "sensitivity": sum(p >= threshold for p in tb) / len(tb) if tb else None,
        "specificity": sum(p < threshold for p in normal) / len(normal) if normal else None,
    }


def detect_drift(scans, window: int = DRIFT_WINDOW) -> dict:
    """Compare the flag rate of the latest `window` scans with the `window` scans before them."""
    flags = [s["flagged"] for s in scans]
    recent, baseline = flags[-window:], flags[-2 * window:-window]
    if len(recent) < DRIFT_MIN_PER_WINDOW or len(baseline) < DRIFT_MIN_PER_WINDOW:
        return {"status": "insufficient_data", "recent_flag_rate": None, "baseline_flag_rate": None}
    r, b = sum(recent) / len(recent), sum(baseline) / len(baseline)
    return {
        "status": "drift" if abs(r - b) >= DRIFT_ALERT_DELTA else "stable",
        "recent_flag_rate": r,
        "baseline_flag_rate": b,
    }


def forecast_arrivals(scans, horizon_days: int = 7, today: datetime | None = None) -> dict | None:
    """Expected films/day for the next `horizon_days`, from the mean volume of each weekday so far.

    Returns None when fewer than MIN_FORECAST_DAYS distinct days have been logged.
    """
    per_day: dict = defaultdict(int)
    for s in scans:
        per_day[datetime.fromtimestamp(s["ts"]).date()] += 1
    if len(per_day) < MIN_FORECAST_DAYS:
        return None

    by_weekday: dict = defaultdict(list)
    for day, n in per_day.items():
        by_weekday[day.weekday()].append(n)
    overall = sum(per_day.values()) / len(per_day)

    start = (today or datetime.now()).date() + timedelta(days=1)
    days = []
    for i in range(horizon_days):
        d = start + timedelta(days=i)
        counts = by_weekday.get(d.weekday())
        days.append({"date": d.isoformat(), "expected": sum(counts) / len(counts) if counts else overall})
    return {
        "history_days": len(per_day),
        "mean_per_day": overall,
        "next_days": days,
    }
