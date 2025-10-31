import os
import sqlite3
from typing import Any, Dict, List

# DB path shared with the app (via env)
DB_PATH = os.getenv("DB_PATH", "./data/pick6.db")


def _get_conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15, isolation_level=None)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA busy_timeout=5000;")
    cur.execute("PRAGMA foreign_keys=ON;")
    cur.close()
    return conn


def _now_iso() -> str:
    # UTC-ish timestamp; matches app convention
    import time

    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())


def ensure_proj_schema() -> None:
    sql = """
    CREATE TABLE IF NOT EXISTS projections (
      league       TEXT NOT NULL,
      player_name  TEXT NOT NULL,
      stat_name    TEXT NOT NULL,
      projection   REAL NOT NULL,
      model        TEXT NOT NULL DEFAULT 'default',
      source       TEXT,
      last_updated TEXT NOT NULL,
      PRIMARY KEY (league, player_name, stat_name, model)
    );
    """
    idx = """
    CREATE INDEX IF NOT EXISTS idx_proj_league_stat_model
      ON projections(league, stat_name, model);
    CREATE INDEX IF NOT EXISTS idx_proj_last_updated
      ON projections(last_updated);
    """
    con = _get_conn()
    try:
        con.executescript(sql)
        con.executescript(idx)
    finally:
        con.close()


def upsert_projections(rows: List[Dict[str, Any]]) -> int:
    """
    Upsert a batch of projection rows.
    Expected keys per row:
      league, player_name, stat_name, projection, model, source
    """
    if not rows:
        return 0
    now = _now_iso()
    data: List[tuple] = []
    for r in rows:
        league = (r.get("league") or "cfb").strip().lower()
        player_name = str(r.get("player_name", "")).strip()
        stat_name = str(r.get("stat_name", "")).strip().lower()
        model = (r.get("model") or "default").strip().lower()
        source = (r.get("source") or "model").strip().lower()
        if not player_name or not stat_name:
            continue
        projection = float(r.get("projection"))
        data.append((league, player_name, stat_name, projection, model, source, now))

    if not data:
        return 0

    sql = """
    INSERT INTO projections
      (league, player_name, stat_name, projection, model, source, last_updated)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(league, player_name, stat_name, model)
    DO UPDATE SET
      projection   = excluded.projection,
      source       = COALESCE(excluded.source, projections.source),
      last_updated = excluded.last_updated;
    """
    con = _get_conn()
    try:
        cur = con.executemany(sql, data)
        con.commit()
        return int(cur.rowcount if cur.rowcount is not None else len(data))
    finally:
        con.close()


__all__ = ["ensure_proj_schema", "upsert_projections", "_get_conn"]
# ----------------------------
# Player Meta (team/game) I/O
# ----------------------------
from typing import List, Dict, Any
from datetime import datetime, timezone

def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

def ensure_player_meta_schema(engine=None) -> None:
    """
    Creates player_meta(league, player_name) PK + indexes. Ignores engine; uses same DB as _get_conn().
    """
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS player_meta (
      league TEXT NOT NULL,
      player_name TEXT NOT NULL,
      team TEXT,
      game TEXT,
      last_updated TEXT NOT NULL,
      PRIMARY KEY (league, player_name)
    );
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS ix_player_meta_team ON player_meta (league, team);")
    conn.commit()
    cur.close()
    conn.close()

def upsert_player_meta(rows: List[Dict[str, Any]]) -> int:
    """
    Upserts meta rows. Only overwrites team/game when the incoming field is non-empty.
    Returns number of attempted rows (written).
    """
    if not rows:
        return 0
    conn = _get_conn()
    cur = conn.cursor()
    n = 0
    for r in rows:
        lg   = (r.get("league") or "").strip().lower()
        name = (r.get("player_name") or "").strip()
        team = (r.get("team") or "").strip()
        game = (r.get("game") or "").strip()
        if not lg or not name:
            continue
        now = _now_iso()
        cur.execute("""
        INSERT INTO player_meta (league, player_name, team, game, last_updated)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(league, player_name) DO UPDATE SET
            team = COALESCE(NULLIF(excluded.team, ''), player_meta.team),
            game = COALESCE(NULLIF(excluded.game, ''), player_meta.game),
            last_updated = excluded.last_updated
        """, (lg, name, team, game, now))
        n += 1
    conn.commit()
    cur.close()
    conn.close()
    return n
