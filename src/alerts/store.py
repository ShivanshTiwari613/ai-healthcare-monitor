from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from src.alerts.levels import RiskLevel
from src.config import ALERTS_DB


SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL    NOT NULL,
    patient_id  TEXT    NOT NULL,
    level       TEXT    NOT NULL,
    nn_score    REAL    NOT NULL,
    fuzzy_score REAL    NOT NULL,
    reason      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_patient_ts ON alerts(patient_id, ts);
"""


class AlertStore:
    def __init__(self, path: str | Path = ALERTS_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def log(
        self,
        patient_id: str,
        level: RiskLevel | str,
        nn_score: float,
        fuzzy_score: float,
        reason: str,
        ts: float | None = None,
    ) -> int:
        level = RiskLevel.parse(level) if isinstance(level, str) else level
        if not level.is_alert:
            return -1
        ts = ts if ts is not None else time.time()
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO alerts(ts, patient_id, level, nn_score, fuzzy_score, reason) VALUES (?,?,?,?,?,?)",
                (ts, patient_id, level.value, float(nn_score), float(fuzzy_score), reason),
            )
            return int(cur.lastrowid)

    def recent(self, patient_id: str | None = None, limit: int = 20) -> list[dict]:
        with self._conn() as c:
            if patient_id:
                rows = c.execute(
                    "SELECT * FROM alerts WHERE patient_id = ? ORDER BY ts DESC LIMIT ?",
                    (patient_id, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM alerts ORDER BY ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def count_by_level(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT level, COUNT(*) as n FROM alerts GROUP BY level").fetchall()
        return {r["level"]: r["n"] for r in rows}

    def clear(self) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM alerts")
