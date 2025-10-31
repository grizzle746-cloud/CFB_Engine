# file: cfb_engine/pick6_sink.py
from __future__ import annotations

import os
import sqlite3
from typing import Any, Dict, List, Mapping, Tuple

"""
Pick6 SQLite sink (updated)

Key changes from prior version:
- Uses real sqlite3 Connection as the context manager (no SQLAlchemy Engine).
- Reads total_changes BEFORE closing the connection to avoid edge cases.
- Adds an index to accelerate `latest` views: (league, player_name, prop, last_updated DESC).
- Documents stable `offer_id` guidance: prefer a DK/market ID that does NOT include the line value.

Schema notes:
- `offer_id` should be a stable identifier for a market (no threshold in the ID).
  This ensures line moves update the same row instead of creating a new one.
- If you cannot obtain a stable ID client-side, you may still pass any string; the server
  will upsert by (league, offer_id). You can choose to include threshold in that string
  if you want distinct rows per line, but the default guidance is to keep it stable.
"""

# --- Config -------------------------------------------------------------------
def _db_path() -> str:
    # Keep in lockstep with app/main.py's DB_PATH env var.
    return os.environ.get("DB_PATH", "./data/pick6.db")

def _ensure_parent_dir(path: str) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)

def _get_conn() -> sqlite3.Connection:
    """
    Opens a fresh SQLite connection per call.
    Why: thread-safety and isolation for FastAPI workers.
    """
    path = _db_path()
    _ensure_parent_dir(path)
    con = sqlite3.connect(path, detect_types=sqlite3.PARSE_DECLTYPES, timeout=15)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    # Pragmas: WAL for concurrency; avoid fsync storms; reasonable busy timeout.
    try:
        cur.execute("PRAGMA journal_mode=WAL;")
    except Exception:
        pass  # e.g., :memory:
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA busy_timeout=5000;")
    cur.execute("PRAGMA foreign_keys=ON;")
    cur.close()
    return con

# --- Schema -------------------------------------------------------------------
_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS pick6_rows (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    league       TEXT    NOT NULL,
    offer_id     TEXT    NOT NULL,     -- GUID/stable id; prefer NOT including threshold
    player_name  TEXT    NOT NULL,
    prop         TEXT    NOT NULL,     -- e.g., 'Passing Yards'
    stat_name    TEXT    NOT NULL,     -- e.g., 'pass_yds'
    threshold    REAL    NOT NULL,
    team         TEXT    NOT NULL DEFAULT '',
    opponent     TEXT    NOT NULL DEFAULT '',
    kickoff_et   TEXT    NOT NULL DEFAULT '',
    source       TEXT    NOT NULL DEFAULT 'pick6_net',
    last_updated TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S','now')),
    created_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S','now')),
    UNIQUE(league, offer_id)
);

CREATE INDEX IF NOT EXISTS ix_pick6_rows_recent
  ON pick6_rows (league, last_updated DESC);

-- Accelerates distinct-latest queries by player/prop
CREATE INDEX IF NOT EXISTS ix_pick6_rows_latest
  ON pick6_rows (league, player_name, prop, last_updated DESC);
"""

def ensure_sink_schema() -> Dict[str, int]:
    """Idempotent DDL. Also backfills missing columns if table pre-existed.

    Returns
    -------
    {"ok": 1} on success.
    """
    con = _get_conn()
    try:
        with con:
            con.executescript(_CREATE_SQL)
            # Backfill created_at if older DB exists without it.
            cols = {r[1] for r in con.execute("PRAGMA table_info(pick6_rows)")}  # name is col index 1
            if "created_at" not in cols:
                con.execute(
                    "ALTER TABLE pick6_rows "
                    "ADD COLUMN created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S','now'))"
                )
    finally:
        con.close()
    return {"ok": 1}

# --- Upsert -------------------------------------------------------------------
_REQUIRED: Tuple[str, ...] = (
    "league",
    "offer_id",
    "player_name",
    "prop",
    "stat_name",
    "threshold",
)
_DEFAULTS: Dict[str, Any] = {
    "team": "",
    "opponent": "",
    "kickoff_et": "",
    "source": "pick6_net",
}

def _normalize_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    # Validate required keys early (fast fail).
    for k in _REQUIRED:
        if k not in row:
            raise ValueError(f"missing required field: {k}")
    out = dict(row)
    # Fill defaults.
    for k, v in _DEFAULTS.items():
        out.setdefault(k, v)
    # Canonicalize simple fields.
    out["league"] = str(out["league"]).strip().lower()
    out["player_name"] = str(out["player_name"]).strip()
    out["prop"] = str(out["prop"]).strip()
    out["stat_name"] = str(out["stat_name"]).strip().lower()
    out["team"] = str(out["team"]).strip()
    out["opponent"] = str(out["opponent"]).strip()
    out["kickoff_et"] = str(out["kickoff_et"]).strip()
    out["source"] = (str(out["source"]).strip().lower() or "pick6_net")
    out["threshold"] = float(out["threshold"])
    return out

# Use DB clock for timestamps to avoid app clock skew.
_UPSERT_SQL = """
INSERT INTO pick6_rows (
  league, offer_id, player_name, prop, stat_name, threshold,
  team, opponent, kickoff_et, source, last_updated
) VALUES (
  :league, :offer_id, :player_name, :prop, :stat_name, :threshold,
  :team, :opponent, :kickoff_et, :source, strftime('%Y-%m-%d %H:%M:%S','now')
)
ON CONFLICT(league, offer_id) DO UPDATE SET
  player_name = excluded.player_name,
  prop        = excluded.prop,
  stat_name   = excluded.stat_name,
  threshold   = excluded.threshold,
  team        = excluded.team,
  opponent    = excluded.opponent,
  kickoff_et  = excluded.kickoff_et,
  source      = excluded.source,
  last_updated= excluded.last_updated
-- Guard to avoid no-op updates (keeps last_updated stable if identical).
WHERE pick6_rows.player_name != excluded.player_name
   OR pick6_rows.prop        != excluded.prop
   OR pick6_rows.stat_name   != excluded.stat_name
   OR pick6_rows.threshold   != excluded.threshold
   OR pick6_rows.team        != excluded.team
   OR pick6_rows.opponent    != excluded.opponent
   OR pick6_rows.kickoff_et  != excluded.kickoff_et
   OR pick6_rows.source      != excluded.source
;
"""

def upsert_pick6_rows(rows: List[Dict[str, Any]]) -> int:
    """
    Inserts/updates by (league, offer_id). Returns number of changed rows.
    Why: `total_changes` gives inserts + real updates, excluding no-ops.
    """
    if not rows:
        return 0
    batch = [_normalize_row(r) for r in rows]

    con = _get_conn()
    try:
        before = con.total_changes
        with con:
            con.executemany(_UPSERT_SQL, batch)
        changed = con.total_changes - before
    finally:
        con.close()
    return changed

# --- Quick self-test -----------------------------------------------------------
if __name__ == "__main__":
    os.environ["DB_PATH"] = ":memory:"
    ensure_sink_schema()
    r1 = {
        "league": "cfb",
        # Prefer a stable offer_id (no threshold inside):
        "offer_id": "cfb:john_doe:passing_yards",
        "player_name": "John Doe",
        "prop": "Passing Yards",
        "stat_name": "pass_yds",
        "threshold": 275.5,
        "team": "ABC",
        "opponent": "XYZ",
        "kickoff_et": "2025-10-31 19:00:00",
        "source": "pick6_net",
    }
    assert upsert_pick6_rows([r1]) == 1
    assert upsert_pick6_rows([r1]) == 0  # no-op
    r2 = dict(r1, threshold=300.0)
    assert upsert_pick6_rows([r2]) == 1
    print("pick6_sink OK")
