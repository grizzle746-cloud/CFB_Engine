from fastapi import APIRouter
import os, sqlite3

router = APIRouter()

def _connect():
    path = os.environ.get("DB_PATH", os.path.join(os.getcwd(), "data", "pick6.db"))
    con = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    return con

@router.post("/admin/ensure-index")
def ensure_index():
    with _connect() as con:
        con.executescript("""
            CREATE INDEX IF NOT EXISTS idx_pick6_last_updated ON pick6_rows(last_updated);
            CREATE INDEX IF NOT EXISTS idx_pick6_stat ON pick6_rows(league, stat_name);
            CREATE INDEX IF NOT EXISTS idx_proj_league_stat ON projections(league, stat_name);
        """)
    return {"ok": True}

@router.get("/admin/db-info")
def db_info():
    with _connect() as con:
        jm = con.execute("PRAGMA journal_mode").fetchone()[0]
        sy = con.execute("PRAGMA synchronous").fetchone()[0]
    return {"journal_mode": jm, "synchronous": sy}
