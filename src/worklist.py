"""
Persistent reading worklist: every uploaded film becomes a case that moves
queued -> processing -> done (or error), and then gets a reviewer outcome.

SQLite file (default data/worklist.db) plus a per-case folder of display
images under data/cases/<id>/. Both stay on this machine; nothing is sent
anywhere. Sample films (the built-in demo set) are stored like any other case
but flagged `is_sample`, and are excluded from the learning signals (suggested
threshold, drift, volume forecast) so demo clicks never count at a real site.

`scans()` and `labeled()` deliberately mirror src/feedback_store.FeedbackStore,
so src/insights.py works on either store.
"""
import json
import shutil
import sqlite3
import threading
import time
from pathlib import Path

DEFAULT_DB = Path("data/worklist.db")
DEFAULT_CASE_DIR = Path("data/cases")

# "receiving": row exists but its image is still being written, so the worker must not claim it yet.
STATUSES = ("receiving", "queued", "processing", "done", "error")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    filename TEXT NOT NULL,
    source_format TEXT,
    is_sample INTEGER NOT NULL DEFAULT 0,
    patient_id TEXT,
    accession TEXT,
    study_date TEXT,
    modality TEXT,
    view_position TEXT,
    patient_sex TEXT,
    patient_age TEXT,
    width INTEGER,
    height INTEGER,
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT,
    probability REAL,
    threshold_at_scoring REAL,
    flagged_at_scoring INTEGER,
    unfamiliar INTEGER,
    ood_distance REAL,
    lung_changes INTEGER,
    warnings TEXT NOT NULL DEFAULT '[]',
    model_version TEXT,
    scored_at REAL,
    review_label INTEGER CHECK (review_label IN (0, 1)),
    review_note TEXT,
    reviewer TEXT,
    reviewed_at REAL
);
CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
CREATE INDEX IF NOT EXISTS idx_cases_created ON cases(created_at);
"""

_METADATA_FIELDS = ("patient_id", "accession", "study_date", "modality", "view_position",
                    "patient_sex", "patient_age")


class CaseStore:
    def __init__(self, db_path=DEFAULT_DB, case_dir=DEFAULT_CASE_DIR):
        self.db_path = Path(db_path)
        self.case_dir = Path(case_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.case_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)
            if "lung_changes" not in {col["name"] for col in c.execute("PRAGMA table_info(cases)")}:
                c.execute("ALTER TABLE cases ADD COLUMN lung_changes INTEGER")  # a worklist from before the second check

    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    # ---- files ---------------------------------------------------------------
    def folder(self, case_id: int) -> Path:
        return self.case_dir / str(case_id)

    def image_path(self, case_id: int, kind: str) -> Path:
        if kind not in ("original", "heatmap", "model_input"):
            raise ValueError(kind)
        return self.folder(case_id) / f"{kind}.png"

    # ---- lifecycle -----------------------------------------------------------
    def create(self, filename: str, source_format: str, metadata: dict | None = None,
               warnings: list | None = None, is_sample: bool = False, width: int | None = None,
               height: int | None = None, created_at: float | None = None, status: str = "queued") -> int:
        """status="receiving" keeps the case out of the queue until mark_queued(), so the
        worker never reads an image that is still being written."""
        if status not in ("receiving", "queued"):
            raise ValueError(status)
        metadata = metadata or {}
        cols = ["created_at", "filename", "source_format", "is_sample", "warnings", "width", "height", "status",
                *_METADATA_FIELDS]
        vals = [created_at if created_at is not None else time.time(), filename, source_format, int(is_sample),
                json.dumps(warnings or []), width, height, status, *[metadata.get(f) for f in _METADATA_FIELDS]]
        with self._lock, self._conn() as c:
            cur = c.execute(f"INSERT INTO cases ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)
            case_id = cur.lastrowid
        self.folder(case_id).mkdir(parents=True, exist_ok=True)
        return case_id

    def mark_queued(self, case_id: int) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE cases SET status = 'queued' WHERE id = ? AND status = 'receiving'", (case_id,))

    def claim_next(self) -> dict | None:
        """Atomically move the oldest queued case to `processing` and return it."""
        with self._lock, self._conn() as c:
            row = c.execute("SELECT id FROM cases WHERE status = 'queued' ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return None
            c.execute("UPDATE cases SET status = 'processing' WHERE id = ?", (row["id"],))
        return self.get(row["id"])

    def requeue_interrupted(self) -> int:
        """After a crash or restart: `processing` cases go back to the queue; `receiving`
        cases are queued if their image made it to disk, otherwise marked as failed."""
        with self._conn() as c:
            receiving = [r["id"] for r in c.execute("SELECT id FROM cases WHERE status = 'receiving'")]
        for case_id in receiving:
            if self.image_path(case_id, "original").exists():
                self.mark_queued(case_id)
            else:
                self.fail(case_id, "Upload was interrupted before the image was saved")
        with self._lock, self._conn() as c:
            return c.execute("UPDATE cases SET status = 'queued' WHERE status = 'processing'").rowcount + len(receiving)

    def requeue_all_scored(self) -> int:
        """Re-score every finished case (e.g. after a model upgrade); reviews are kept."""
        with self._lock, self._conn() as c:
            return c.execute("UPDATE cases SET status = 'queued' WHERE status IN ('done', 'error')").rowcount

    def complete(self, case_id: int, probability: float, threshold: float, unfamiliar: bool | None,
                 ood_distance: float | None, warnings: list, model_version: str,
                 lung_changes: bool | None = None) -> None:
        """lung_changes: the second check's answer, stored for flagged films too (None: not checked)."""
        with self._lock, self._conn() as c:
            c.execute(
                "UPDATE cases SET status = 'done', error = NULL, probability = ?, threshold_at_scoring = ?, "
                "flagged_at_scoring = ?, unfamiliar = ?, ood_distance = ?, lung_changes = ?, warnings = ?, model_version = ?, "
                "scored_at = ? WHERE id = ?",
                (probability, threshold, int(probability >= threshold),
                 None if unfamiliar is None else int(unfamiliar), ood_distance,
                 None if lung_changes is None else int(lung_changes), json.dumps(warnings),
                 model_version, time.time(), case_id))

    def fail(self, case_id: int, error: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE cases SET status = 'error', error = ? WHERE id = ?", (error[:500], case_id))

    def set_review(self, case_id: int, label: int | None, note: str | None = None,
                   reviewer: str | None = None) -> None:
        """label 1 = confirmed TB, 0 = not TB, None clears the review."""
        if label not in (0, 1, None):
            raise ValueError("label must be 0, 1 or null")
        with self._lock, self._conn() as c:
            if c.execute("SELECT 1 FROM cases WHERE id = ?", (case_id,)).fetchone() is None:
                raise KeyError(case_id)
            c.execute(
                "UPDATE cases SET review_label = ?, review_note = ?, reviewer = ?, reviewed_at = ? WHERE id = ?",
                (label, (note or None), (reviewer or None), None if label is None else time.time(), case_id))

    def delete(self, case_id: int) -> bool:
        with self._lock, self._conn() as c:
            n = c.execute("DELETE FROM cases WHERE id = ?", (case_id,)).rowcount
        shutil.rmtree(self.folder(case_id), ignore_errors=True)
        return n > 0

    def delete_samples(self) -> int:
        with self._conn() as c:
            ids = [r["id"] for r in c.execute("SELECT id FROM cases WHERE is_sample = 1")]
        for i in ids:
            self.delete(i)
        return len(ids)

    # ---- reads ---------------------------------------------------------------
    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["warnings"] = json.loads(d["warnings"] or "[]")
        d["is_sample"] = bool(d["is_sample"])
        for k in ("flagged_at_scoring", "unfamiliar", "lung_changes"):
            d[k] = None if d[k] is None else bool(d[k])
        return d

    def get(self, case_id: int) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
        return self._row(r) if r else None

    def all(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM cases ORDER BY id").fetchall()
        return [self._row(r) for r in rows]

    def counts(self) -> dict:
        with self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) n FROM cases GROUP BY status").fetchall()
        out = {s: 0 for s in STATUSES}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    # ---- learning signals (same shape as FeedbackStore) ----------------------
    def scans(self) -> list[dict]:
        """Scored, non-sample cases oldest-first: ts, probability, flagged (as flagged when scored)."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT created_at AS ts, probability, flagged_at_scoring AS flagged FROM cases "
                "WHERE status = 'done' AND is_sample = 0 ORDER BY created_at, id").fetchall()
        return [dict(r) for r in rows]

    def labeled(self, model_version: str | None = None) -> list[tuple[int, float]]:
        """(label, probability) for every reviewed, scored, non-sample case.

        With `model_version`, only cases scored by that model: probabilities from different models
        are on different scales, so a threshold must come from one model's scores.
        """
        sql = ("SELECT review_label, probability FROM cases WHERE review_label IS NOT NULL "
               "AND status = 'done' AND is_sample = 0")
        args: tuple = ()
        if model_version is not None:
            sql += " AND model_version = ?"
            args = (model_version,)
        with self._conn() as c:
            rows = c.execute(sql, args).fetchall()
        return [(r["review_label"], r["probability"]) for r in rows]

    def waiting(self, model_version: str) -> list[float]:
        """Probabilities of the films this model scored that no reviewer has signed off (no samples)."""
        with self._conn() as c:
            rows = c.execute("SELECT probability FROM cases WHERE review_label IS NULL AND status = 'done' "
                             "AND is_sample = 0 AND model_version = ?", (model_version,)).fetchall()
        return [r["probability"] for r in rows]
