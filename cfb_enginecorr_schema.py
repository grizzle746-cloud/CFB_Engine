# cfb_engine/corr_schema.py
from __future__ import annotations
from typing import Dict, Any
from sqlalchemy.engine import Engine

CREATE_TABLES_SQL = [
    """
    CREATE TABLE IF NOT EXISTS corr_factors (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      season INTEGER NOT NULL,
      week   INTEGER NOT NULL,
      team   TEXT    NOT NULL,
      opponent TEXT  NOT NULL,
      market TEXT    NOT NULL,        -- 'pass_yds' | 'rush_yds' | 'rec_yds'
      corr_score REAL NOT NULL,       -- [-1..+1]
      feature_json TEXT NOT NULL DEFAULT '{}',
      last_updated TEXT NOT NULL
    );
    """,
]

CREATE_INDEXES_SQL = [
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_corr_factors_uniq
    ON corr_factors (season, week, team, market);
    """,
    """
    CREATE INDEX IF NOT EXISTS ix_corr_factors_lookup
    ON corr_factors (season, week, team);
    """,
]

def ensure_corr_schema(engine: Engine) -> Dict[str, Any]:
    """Idempotent: creates corr tables and indexes if missing."""
    created = {"tables": 0, "indexes": 0}
    with engine.begin() as conn:
        for sql in CREATE_TABLES_SQL:
            conn.exec_driver_sql(sql)
        for sql in CREATE_INDEXES_SQL:
            try:
                conn.exec_driver_sql(sql)
                created["indexes"] += 1
            except Exception:
                pass
    return created
