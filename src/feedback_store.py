"""
SQLite log of every scored film plus the reviewer's confirmed outcome.

This is what lets the app learn from use: confirmed outcomes feed threshold
re-tuning, drift monitoring and arrival-volume forecasting (src/insights.py).
Only scores, flags and reviewer labels are stored -- never the images.
"""
import sqlite3
import time
from pathlib import Path

DEFAULT_PATH = Path("data/feedback.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    filename TEXT NOT NULL,
    probability REAL NOT NULL,
    flagged INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    scan_id INTEGER PRIMARY KEY REFERENCES scans(id),
    label INTEGER NOT NULL CHECK (label IN (0, 1)),
    ts REAL NOT NULL
);
"""


class FeedbackStore:
    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def log_scan(self, filename: str, probability: float, flagged: bool, ts: float | None = None) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO scans (ts, filename, probability, flagged) VALUES (?, ?, ?, ?)",
                (ts if ts is not None else time.time(), filename, probability, int(flagged)),
            )
            return cur.lastrowid

    def add_feedback(self, scan_id: int, label: int) -> None:
        """Record (or overwrite) the reviewer's confirmed label: 1 = TB, 0 = not TB."""
        if label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        with self._conn() as c:
            if c.execute("SELECT 1 FROM scans WHERE id = ?", (scan_id,)).fetchone() is None:
                raise KeyError(scan_id)
            c.execute(
                "INSERT INTO feedback (scan_id, label, ts) VALUES (?, ?, ?) "
                "ON CONFLICT(scan_id) DO UPDATE SET label = excluded.label, ts = excluded.ts",
                (scan_id, label, time.time()),
            )

    def labeled(self) -> list[tuple[int, float]]:
        """(label, probability) for every scan a reviewer has confirmed."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT f.label, s.probability FROM feedback f JOIN scans s ON s.id = f.scan_id"
            ).fetchall()
        return [(r["label"], r["probability"]) for r in rows]

    def scans(self) -> list[dict]:
        """All scans oldest-first: ts, probability, flagged."""
        with self._conn() as c:
            rows = c.execute("SELECT ts, probability, flagged FROM scans ORDER BY ts, id").fetchall()
        return [dict(r) for r in rows]
