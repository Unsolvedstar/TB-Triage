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


def detect_drift(scans, window: int = DRIFT_WINDOW, threshold: float | None = None) -> dict:
    """Compare the flag rate of the latest `window` scans with the `window` scans before them.

    With `threshold`, both windows are re-flagged at that one threshold from their stored
    probabilities, so a threshold change (learning, site calibration) is not mistaken for drift
    in the incoming films. Without it, each scan's flag as recorded when it was scored is used.
    """
    if threshold is None:
        flags = [bool(s["flagged"]) for s in scans]
    else:
        flags = [s["probability"] >= threshold for s in scans]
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


def daily_volume(cases, days: int = 30, today: datetime | None = None) -> list[dict]:
    """Per-day counts over the last `days` days: films received, flagged when scored, reviewed."""
    end = (today or datetime.now()).date()
    start = end - timedelta(days=days - 1)
    rows = {start + timedelta(days=i): {"received": 0, "flagged": 0, "reviewed": 0} for i in range(days)}
    for c in cases:
        d = datetime.fromtimestamp(c["created_at"]).date()
        if d in rows:
            rows[d]["received"] += 1
            rows[d]["flagged"] += int(bool(c.get("flagged_at_scoring")))
        if c.get("reviewed_at"):
            r = datetime.fromtimestamp(c["reviewed_at"]).date()
            if r in rows:
                rows[r]["reviewed"] += 1
    return [{"date": d.isoformat(), **v} for d, v in rows.items()]


def score_histogram(cases, bins: int = 20) -> list[dict]:
    """TB-probability histogram of scored films, split by reviewer outcome."""
    out = [{"lo": i / bins, "hi": (i + 1) / bins, "tb": 0, "not_tb": 0, "unreviewed": 0} for i in range(bins)]
    for c in cases:
        p = c.get("probability")
        if c.get("status") != "done" or p is None:
            continue
        b = out[min(int(p * bins), bins - 1)]
        key = {1: "tb", 0: "not_tb"}.get(c.get("review_label"), "unreviewed")
        b[key] += 1
    return out


def _median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def review_turnaround(cases, threshold: float) -> dict:
    """Median hours from upload to review for flagged vs unflagged films, and how many
    flagged films are still waiting. This is the number triage is meant to move."""
    flagged, unflagged, waiting_flagged, waiting_other = [], [], 0, 0
    for c in cases:
        p = c.get("probability")
        if c.get("status") != "done" or p is None:
            continue
        is_flagged = p >= threshold
        if c.get("reviewed_at"):
            hours = (c["reviewed_at"] - c["created_at"]) / 3600
            (flagged if is_flagged else unflagged).append(hours)
        elif is_flagged:
            waiting_flagged += 1
        else:
            waiting_other += 1
    return {
        "median_hours_flagged": _median(flagged),
        "median_hours_unflagged": _median(unflagged),
        "n_reviewed_flagged": len(flagged),
        "n_reviewed_unflagged": len(unflagged),
        "waiting_flagged": waiting_flagged,
        "waiting_unflagged": waiting_other,
    }
