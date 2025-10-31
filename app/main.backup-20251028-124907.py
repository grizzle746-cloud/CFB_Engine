# file: app/main.py
import os
import io
import csv
import json
import hashlib
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple, Set
from collections import defaultdict

from fastapi import FastAPI, Request, Header, HTTPException, Query, Depends
from fastapi.responses import JSONResponse, HTMLResponse, Response
from pydantic import BaseModel, Field, ValidationError, validator

from sqlalchemy import create_engine, text, event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.engine import Engine

# Correlation: schema + job runner
from cfb_engine.corr_schema import ensure_corr_schema
from cfb_engine.jobs.cfbd_corr import run as run_corr_job

# Pick6 sink (schema + upsert)
from cfb_engine.pick6_sink import ensure_sink_schema, upsert_pick6_rows

# Projections sink imports
from cfb_engine.projections_sink import ensure_proj_schema, upsert_projections

# ---------- HELPERS (under imports) ----------
def canonical_offer_id(league: str, player_name: str, prop: str, threshold: float) -> str:
    # why: stable lowercase key; round to <=3 decimals to dedupe "9.0" vs "9"
    t = f"{float(threshold):.3f}".rstrip("0").rstrip(".")
    return f"{(league or '').strip().lower()}:" \
           f"{(player_name or '').strip().lower()}:" \
           f"{(prop or '').strip().lower()}"

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

def fmt_threshold(x: float) -> str:
    x = float(x)
    return str(int(x)) if x.is_integer() else str(x).rstrip("0").rstrip(".")

def offer_key(player_name: str, prop: str, threshold: float) -> str:
    return f"{player_name}:{prop}:{fmt_threshold(threshold)}"

def hash_row(d: Dict[str, Any]) -> str:
    canon = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(canon.encode("utf-8")).hexdigest()

def _looks_row(o: Any) -> bool:
    if not isinstance(o, dict):
        return False
    need = ["player_name", "stat_name", "threshold", "prop"]
    return all(k in o for k in need)

def parse_body_to_rows(body: str) -> List[Dict[str, Any]]:
    try:
        obj = json.loads(body)
        if isinstance(obj, dict):
            obj = [obj]
        if isinstance(obj, list):
            rows: List[Dict[str, Any]] = []
            for x in obj:
                if isinstance(x, list):
                    rows.extend([y for y in x if _looks_row(y)])
                elif _looks_row(x):
                    rows.append(x)
            if rows:
                return rows
    except Exception:
        pass
    out: List[Dict[str, Any]] = []
    for ln in (ln.strip() for ln in body.splitlines() if ln.strip()):
        if ln.lower().startswith("data:"):
            ln = ln[5:].strip()
        try:
            o = json.loads(ln)
            if isinstance(o, dict) and _looks_row(o):
                out.append(o)
            elif isinstance(o, list):
                out.extend([y for y in o if isinstance(y, dict) and _looks_row(y)])
        except Exception:
            continue
    return out

def normalize_rows(raw_rows: Iterable[Dict[str, Any]], header_league: Optional[str]) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for r in raw_rows:
        try:
            model = OfferIn(**r)
        except ValidationError:
            continue
        league = model.league or (header_league or "cfb").strip().lower()
        player_name = model.player_name
        prop        = model.prop
        stat_name   = model.stat_name
        try:
            threshold = float(model.threshold)
        except Exception:
            continue
        payload.append({
            "offer_id":    offer_key(player_name, prop, threshold),  # replaced in /pick6 via canonical_offer_id
            "raw_id":      hash_row({
                "player_name": player_name,
                "prop":        prop,
                "stat_name":   stat_name,
                "threshold":   threshold,
                "league":      league,
            }),
            "league":      league,
            "market":      prop,
            "stat_name":   stat_name,
            "player_id":   model.player_id,
            "player_name": player_name,
            "team":        (model.team or ""),
            "opponent":    (model.opponent or ""),
            "threshold":   threshold,
            "line_type":   model.line_type,
            "created_at":  now_iso(),
        })
    return payload

def dedup_rows(payload: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Set[Tuple[str, str, str, float]] = set()
    out: List[Dict[str, Any]] = []
    for p in payload:
        key = (p["league"], p["market"], p["player_name"], float(p["threshold"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out

def require_token(x_token: Optional[str] = Header(None, alias="X-Token")) -> None:
    if os.getenv("API_TOKEN", "").strip() and (not x_token or x_token.strip() != os.getenv("API_TOKEN", "").strip()):
        raise HTTPException(status_code=401, detail="Unauthorized (bad X-Token)")

# ---------- ENV & ENGINE ----------
DB_PATH = os.getenv("DB_PATH", "./data/pick6.db")
os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
API_TOKEN = (os.getenv("API_TOKEN", "") or "").strip()

def _connect_pragmas(dbapi_conn, _):
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA busy_timeout=5000;")
    cur.execute("PRAGMA foreign_keys=ON;")
    cur.close()

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False, "timeout": 15},
    future=True,
)
event.listen(engine, "connect", _connect_pragmas)

# ---------- DB BOOTSTRAP ----------
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS offers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  raw_id TEXT,
  offer_id TEXT,
  league TEXT NOT NULL,
  market TEXT NOT NULL,
  stat_name TEXT NOT NULL,
  player_id TEXT,
  player_name TEXT NOT NULL,
  team TEXT,
  opponent TEXT,
  threshold REAL NOT NULL,
  line_type TEXT,
  created_at TEXT NOT NULL
);
"""

CANON_SQL = """
UPDATE offers
SET offer_id = player_name || ':' || market || ':' ||
  CASE WHEN threshold = CAST(threshold AS INTEGER)
       THEN CAST(CAST(threshold AS INTEGER) AS TEXT)
       ELSE RTRIM(RTRIM(CAST(threshold AS TEXT),'0'),'.')
  END
WHERE offer_id IS NULL
   OR offer_id != player_name || ':' || market || ':' ||
      CASE WHEN threshold = CAST(threshold AS INTEGER)
           THEN CAST(CAST(threshold AS INTEGER) AS TEXT)
           ELSE RTRIM(RTRIM(CAST(threshold AS TEXT),'0'),'.')
      END;
"""

WINDOW_DEDUPE_SQL = """
DELETE FROM offers
WHERE rowid IN (
  SELECT rid FROM (
    SELECT rowid AS rid,
           ROW_NUMBER() OVER (
             PARTITION BY league, market, player_name, threshold
             ORDER BY datetime(created_at) DESC, id DESC, rowid DESC
           ) AS rn
    FROM offers
  )
  WHERE rn > 1
);
"""

FALLBACK_DEDUPE_SQLS = [
    "DROP TABLE IF EXISTS _dedupe;",
    """
    CREATE TEMP TABLE _dedupe AS
      SELECT MIN(id) AS keep_id
      FROM offers
      GROUP BY league, market, player_name, threshold;
    """,
    "DELETE FROM offers WHERE id NOT IN (SELECT keep_id FROM _dedupe);",
    "DROP TABLE IF EXISTS _dedupe;",
]

INDEX_SQL = """
CREATE UNIQUE INDEX IF NOT EXISTS uq_offer4
ON offers (league, market, player_name, threshold);
"""

COUNT_DUPES_SQL = """
SELECT COUNT(*) AS dups
FROM (
  SELECT 1
  FROM offers
  GROUP BY league, market, player_name, threshold
  HAVING COUNT(*) > 1
);
"""

INDEX_EXISTS_SQL = """
SELECT 1
FROM pragma_index_list('offers')
WHERE name = 'uq_offer4'
LIMIT 1;
"""

def _index_exists(conn) -> bool:
    return bool(conn.execute(text(INDEX_EXISTS_SQL)).mappings().first())

def ensure_unique_index(engine: Engine) -> Dict[str, int | bool]:
    rows_canon = 0
    rows_dedup = 0
    with engine.begin() as conn:
        conn.exec_driver_sql(CREATE_TABLE_SQL)
        conn.exec_driver_sql(CANON_SQL)
        rows_canon = conn.execute(text("SELECT changes() AS n")).mappings().one()["n"]
        try:
            conn.exec_driver_sql(WINDOW_DEDUPE_SQL)
        except Exception:
            for sql in FALLBACK_DEDUPE_SQLS:
                try:
                    conn.exec_driver_sql(sql)
                except Exception:
                    pass
        rows_dedup = conn.execute(text("SELECT changes() AS n")).mappings().one()["n"]
        try:
            conn.exec_driver_sql(INDEX_SQL)
        except Exception:
            pass
        present = _index_exists(conn)
        dupes = conn.execute(text(COUNT_DUPES_SQL)).mappings().one()["dups"]
    return {
        "index_present": bool(present),
        "rows_canonicalized": int(rows_canon),
        "rows_deduped": int(rows_dedup),
        "final_dupes": int(dupes),
    }

# first-run attempts
_boot = ensure_unique_index(engine)
_corr_boot = ensure_corr_schema(engine)     # ensure corr tables

# ---------- MODELS ----------
class OfferIn(BaseModel):
    player_name: str = Field(..., min_length=1)
    team: Optional[str] = ""
    opponent: Optional[str] = ""
    stat_name: str = Field(..., min_length=1)
    threshold: float
    prop: str = Field(..., min_length=1)
    league: Optional[str] = None
    kickoff_et: Optional[str] = None
    line_type: Optional[str] = "more_less"
    player_id: Optional[str] = None

    @validator("league", pre=True, always=True)
    def _league_norm(cls, v):
        return (v or "").strip().lower() or None

    @validator("line_type", pre=True, always=True)
    def _line_type_norm(cls, v):
        v = (v or "more_less").strip().lower()
        return v if v in {"more_less", "over_under"} else "more_less"

    @validator("player_name", "stat_name", "prop", pre=True)
    def _strip(cls, v):
        return str(v).strip()

class OfferOut(BaseModel):
    offer_id: str
    player_name: str
    team: Optional[str]
    opponent: Optional[str]
    market: str
    stat_name: str
    threshold: float
    created_at: str

class ProjectionIn(BaseModel):
    player_name: str
    stat_name: str
    projection: float
    league: Optional[str] = None
    model: Optional[str] = "default"
    source: Optional[str] = "model"

    @validator("league", pre=True, always=True)
    def _league_norm(cls, v):
        return (v or "").strip().lower() or None

    @validator("stat_name", "player_name", "model", "source", pre=True)
    def _strip(cls, v):
        return str(v).strip()

class OfferWithProjOut(BaseModel):
    league: str
    offer_id: str
    player_name: str
    prop: str
    stat_name: str
    threshold: float
    projection: Optional[float] = None
    model: Optional[str] = None
    edge: Optional[float] = None
    team: str
    opponent: str
    kickoff_et: str
    source: str
    last_updated: str
    created_at: str

class HealthOut(BaseModel):
    ok: bool
    db: str
    requires_token: bool
    index_ok: bool

# ----- Correlation read API -----
class CorrRow(BaseModel):
    season: int
    week: int
    team: str
    opponent: str
    market: str
    corr_score: float
    last_updated: str
    feature_json: Optional[str] = None

class CorrRowSmoothed(BaseModel):
    season: int
    week: int
    team: str
    opponent: str
    market: str
    corr_score_raw: Optional[float] = None
    corr_score_smooth: float
    method: str
    window: int
    alpha: Optional[float] = None
    last_updated: str

class Pick6RowIn(BaseModel):
    player_name: str = Field(..., description="Display name from DK (e.g., 'Caleb Williams')")
    prop: str = Field(..., description="Human label (e.g., 'Passing Yards')")
    stat_name: str = Field(..., description="Canonical stat key (e.g., 'pass_yds')")
    threshold: float = Field(..., description="Line value (e.g., 275.5)")
    league: Optional[str] = Field(None, description="cfb | nfl | ... (fallbacks to X-League header or 'cfb')")
    team: Optional[str] = ""
    opponent: Optional[str] = ""
    kickoff_et: Optional[str] = ""
    source: Optional[str] = None

# ---------- APP ----------
app = FastAPI(title="CFB Engine Collector", version="0.8.2")

# Initialize sink schema at app startup (not at import time).
@app.on_event("startup")
def _init_sink_schema() -> None:
    ensure_sink_schema()   # pick6
    ensure_proj_schema()   # projections

@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    with engine.begin() as conn:
        index_ok = _index_exists(conn)
    return HealthOut(ok=True, db=DB_PATH, requires_token=bool(API_TOKEN), index_ok=index_ok)

# Quick diagnostics
@app.post("/admin/ensure-index")
def admin_ensure_index(_: None = Depends(require_token)):
    return ensure_unique_index(engine)

@app.get("/admin/db-info")
def admin_db_info(_: None = Depends(require_token)):
    with engine.begin() as conn:
        ver = conn.exec_driver_sql("select sqlite_version() as v").mappings().one()["v"]
        idx = conn.exec_driver_sql("PRAGMA index_list('offers')").mappings().all()
    return {"sqlite_version": ver, "indexes": [dict(r) for r in idx], "boot": _boot}

# ----- Correlation read API -----
def _ewma(scores: List[float], alpha: float) -> float:
    if not scores:
        return 0.0
    s = scores[0]
    for x in scores[1:]:
        s = alpha * x + (1.0 - alpha) * s
    return s

def _sma(scores: List[float]) -> float:
    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))

@app.get("/corr/summary", response_model=List[CorrRow])
def corr_summary(
    team: str,
    season: Optional[int] = Query(None),
    week: Optional[int] = Query(None),
    include_features: int = Query(0, ge=0, le=1),
):
    """
    Read-only correlation rows for a team (CFBD team name, exact match).
    """
    cols = """
      season, week, team, opponent, market, corr_score, last_updated
    """
    if include_features:
        cols += ", feature_json"

    where = ["team = :team"]
    params: Dict[str, Any] = {"team": team}
    if season is not None:
        where.append("season = :season")
        params["season"] = int(season)
    if week is not None:
        where.append("week = :week")
        params["week"] = int(week)

    sql = f"""
      SELECT {cols}
      FROM corr_factors
      WHERE {' AND '.join(where)}
      ORDER BY season DESC, week DESC, market
    """
    with engine.begin() as conn:
        rows = conn.execute(text(sql), params).mappings().all()
    return [CorrRow(**dict(r)) for r in rows]

@app.get("/corr/summary_smooth", response_model=List[CorrRowSmoothed])
def corr_summary_smooth(
    team: str,
    season: Optional[int] = Query(None, description="If omitted, uses latest season for this team in DB"),
    week: Optional[int] = Query(None, description="If omitted, uses latest week available for the resolved season"),
    method: str = Query("ewma", regex="^(ewma|mean)$"),
    window: int = Query(4, ge=1, le=12),
    alpha: float = Query(0.6, ge=0.05, le=0.95, description="Only used when method=ewma"),
):
    """
    Smoothed correlation for a team by market for (season, week).
    """
    with engine.begin() as conn:
        if season is None:
            row = conn.execute(
                text("SELECT MAX(season) AS s FROM corr_factors WHERE team = :team"),
                {"team": team},
            ).mappings().one()
            if not row or row["s"] is None:
                return []
            season = int(row["s"])

        if week is None:
            row = conn.execute(
                text("SELECT MAX(week) AS w FROM corr_factors WHERE team = :team AND season = :season"),
                {"team": team, "season": season},
            ).mappings().one()
            if not row or row["w"] is None:
                return []
            week = int(row["w"])

        hist = conn.execute(
            text("""
                SELECT week, market, corr_score, opponent, last_updated
                FROM corr_factors
                WHERE team = :team AND season = :season AND week <= :week
                ORDER BY week ASC
            """),
            {"team": team, "season": season, "week": week},
        ).mappings().all()

    if not hist:
        return []

    by_market: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in hist:
        by_market[r["market"]].append(dict(r))

    out: List[CorrRowSmoothed] = []
    for market, rows in by_market.items():
        rows_win = rows[-window:]
        scores = [float(r["corr_score"]) for r in rows_win if r["corr_score"] is not None]
        if not scores:
            continue

        smooth = _ewma(scores, alpha) if method == "ewma" else _sma(scores)
        raw_row = next((r for r in rows if int(r["week"]) == int(week)), None)
        corr_raw = float(raw_row["corr_score"]) if raw_row and raw_row["corr_score"] is not None else None
        opponent = (raw_row or rows[-1])["opponent"] or ""
        last_updated = (raw_row or rows[-1])["last_updated"]

        out.append(CorrRowSmoothed(
            season=int(season),
            week=int(week),
            team=team,
            opponent=opponent,
            market=market,
            corr_score_raw=corr_raw,
            corr_score_smooth=float(smooth),
            method=method,
            window=int(window),
            alpha=(float(alpha) if method == "ewma" else None),
            last_updated=last_updated,
        ))

    out.sort(key=lambda r: (r.market, -float(r.corr_score_smooth)))
    return out

# ----- Pick6 sink endpoint -----
@app.post("/pick6")
def pick6_sink(
    rows: List[Pick6RowIn],
    request: Request,
    x_league: Optional[str] = Header(default=None, alias="X-League"),
):
    """
    Accepts a JSON array of Pick6 rows and upserts them into the sink table.
    - League is row.league else X-League header else 'cfb'
    - Source defaults to 'pick6_net' unless row.source provided
    """
    if not rows:
        return {"received": 0, "written": 0}

    to_write: List[Dict[str, Any]] = []
    for r in rows:
        league = (r.league or x_league or "cfb").strip().lower()
        source = (r.source or "pick6_net").strip().lower()

        rec: Dict[str, Any] = {
            "league": league,
            "player_name": r.player_name.strip(),
            "prop": r.prop.strip(),
            "stat_name": r.stat_name.strip().lower(),
            "threshold": float(r.threshold),
            "team": (r.team or "").strip(),
            "opponent": (r.opponent or "").strip(),
            "kickoff_et": (r.kickoff_et or "").strip(),
            "source": source,
        }
        rec["offer_id"] = canonical_offer_id(league, rec["player_name"], rec["prop"], rec["threshold"])
        to_write.append(rec)

    written = upsert_pick6_rows(to_write)
    return {"received": len(rows), "written": int(written)}

# ----- Offers HTML view -----
@app.get("/offers", response_class=HTMLResponse)
def offers_view(
    league: str = Query(..., description="cfb | nfl | ..."),
    limit: int = Query(200, ge=1, le=2000),
):
    sql = text(
        """
        SELECT league, offer_id, player_name, prop, stat_name, threshold,
               team, opponent, kickoff_et, source, last_updated
        FROM pick6_rows
        WHERE league = :league
        ORDER BY datetime(last_updated) DESC
        LIMIT :limit
        """
    )
    with engine.begin() as conn:
        rows = [dict(r) for r in conn.execute(
            sql, {"league": league.strip().lower(), "limit": int(limit)}
        ).mappings().all()]

    def esc(s: Any) -> str:
        # why: prevent HTML injection in quick view
        return (str(s).replace("&", "&amp;")
                      .replace("<", "&lt;")
                      .replace(">", "&gt;") if s is not None else "")

    head = f"""<!doctype html>
    <meta charset="utf-8">
    <style>
      body{{font-family: system-ui, sans-serif; padding:16px}}
      table{{border-collapse:collapse; width:100%}}
      th,td{{border:1px solid #ddd; padding:6px; font-size:14px}}
      th{{background:#fafafa; text-align:left}}
      tr:nth-child(even){{background:#fbfbfb}}
      code{{font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace}}
    </style>
    <h2>Pick6 Offers — Latest (league: {esc(league)})</h2>
    """

    if not rows:
        return HTMLResponse(head + "<p>No rows.</p>")

    cols = ["player_name","prop","stat_name","threshold","team","opponent",
            "kickoff_et","source","last_updated","offer_id"]

    html = head + "<table><thead><tr>" + "".join(f"<th>{esc(c)}</th>" for c in cols) + "</tr></thead><tbody>"
    for r in rows:
        html += "<tr>" + "".join(f"<td><code>{esc(r.get(c,''))}</code></td>" for c in cols) + "</tr>"
    html += "</tbody></table>"
    return HTMLResponse(html)

# ----- Projections sink endpoint
@app.post("/projections")
def projections_sink(
    rows: List[ProjectionIn],
    x_league: Optional[str] = Header(default=None, alias="X-League"),
    x_model: Optional[str] = Header(default=None, alias="X-Model"),
):
    """
    Upsert projections. Body is an array of ProjectionIn.
    - league defaults to X-League or 'cfb'
    - model  defaults to X-Model  or 'default'
    """
    if not rows:
        return {"received": 0, "written": 0}
    to_write: List[Dict[str, Any]] = []
    for r in rows:
        league = (r.league or x_league or "cfb").strip().lower()
        model  = (r.model  or x_model  or "default").strip().lower()
        rec = {
            "league": league,
            "player_name": r.player_name.strip(),
            "stat_name": r.stat_name.strip().lower(),
            "projection": float(r.projection),
            "model": model,
            "source": (r.source or "model").strip().lower(),
        }
        to_write.append(rec)
    written = upsert_projections(to_write)
    return {"received": len(rows), "written": int(written)}

# ----- Pick6 joined with projections (JSON)
@app.get("/pick6/with_projections", response_model=List[OfferWithProjOut])
def pick6_with_projections(
    league: str = Query(..., description="cfb | nfl | ..."),
    model: str = Query("default"),
    min_edge: Optional[float] = Query(None, description="Filter rows where (projection - threshold) >= min_edge"),
    limit: int = Query(200, ge=1, le=1000),
):
    """
    Join latest Pick6 rows with projections on (league, player_name, stat_name).
    Edge = projection - threshold.
    """
    sql = text("""
        SELECT
          p.league, p.offer_id, p.player_name, p.prop, p.stat_name, p.threshold,
          pr.projection, pr.model,
          (pr.projection - p.threshold) AS edge,
          p.team, p.opponent, p.kickoff_et, p.source, p.last_updated,
          COALESCE(p.created_at, p.last_updated) AS created_at
        FROM pick6_rows AS p
        LEFT JOIN projections AS pr
          ON pr.league = p.league
         AND pr.player_name = p.player_name
         AND pr.stat_name = p.stat_name
         AND pr.model = :model
        WHERE p.league = :league
        ORDER BY
          CASE WHEN pr.projection IS NULL THEN 1 ELSE 0 END ASC,
          (pr.projection - p.threshold) DESC,
          datetime(p.last_updated) DESC
        LIMIT :limit
    """)
    params: Dict[str, Any] = {
        "league": league.strip().lower(),
        "model": model.strip().lower(),
        "limit": int(limit),
    }
    with engine.begin() as conn:
        rows = [dict(r) for r in conn.execute(sql, params).mappings().all()]
    if min_edge is not None:
        rows = [r for r in rows if r["edge"] is not None and float(r["edge"]) >= float(min_edge)]
    return [OfferWithProjOut(**r) for r in rows]

# ----- Offers + projections (HTML)
@app.get("/offers/with_projections", response_class=HTMLResponse)
def offers_with_projections(
    league: str = Query(..., description="cfb | nfl | ..."),
    model: str = Query("default"),
    min_edge: float = Query(3.0, description="edge >= this value"),
    limit: int = Query(500, ge=1, le=5000),
):
    sql = text("""
        SELECT
          p.league, p.offer_id, p.player_name, p.prop, p.stat_name, p.threshold,
          pr.projection, pr.model,
          (pr.projection - p.threshold) AS edge,
          p.team, p.opponent, p.kickoff_et, p.source, p.last_updated,
          COALESCE(p.created_at, p.last_updated) AS created_at
        FROM pick6_rows AS p
        LEFT JOIN projections AS pr
          ON pr.league = p.league
         AND pr.player_name = p.player_name
         AND pr.stat_name = p.stat_name
         AND pr.model = :model
        WHERE p.league = :league
        ORDER BY
          CASE WHEN pr.projection IS NULL THEN 1 ELSE 0 END ASC,
          (pr.projection - p.threshold) DESC,
          datetime(p.last_updated) DESC
        LIMIT :limit
    """)
    params = {"league": league.strip().lower(), "model": model.strip().lower(), "limit": int(limit)}
    with engine.begin() as conn:
        rows = [dict(r) for r in conn.execute(sql, params).mappings().all()]
    rows = [r for r in rows if r["edge"] is not None and float(r["edge"]) >= float(min_edge)]

    def esc(s: Any) -> str:
        return (str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;") if s is not None else "")

    q = f"league={esc(league)}&model={esc(model)}&min_edge={esc(min_edge)}&limit={int(limit)}"
    head = f"""<!doctype html>
    <html>
    <head>
      <meta charset="utf-8">
      <title>Value Board — {esc(league)}</title>
      <style>
        body{{font-family: system-ui,-apple-system,Segoe UI,Roboto,Arial; padding:16px}}
        form{{margin:0 0 12px 0; display:flex; gap:8px; align-items:flex-end; flex-wrap:wrap}}
        label{{font-size:12px; color:#444; display:block; margin-bottom:2px}}
        input,select{{padding:6px 8px; border:1px solid #ccc; border-radius:6px; font-size:14px}}
        button{{padding:8px 12px; border:1px solid #999; border-radius:8px; background:#f7f7f7; cursor:pointer}}
        table{{border-collapse:collapse; width:100%}}
        th,td{{border:1px solid #ddd; padding:6px; font-size:14px}}
        th{{background:#fafafa; text-align:left; position:sticky; top:0}}
        tr:nth-child(even){{background:#fbfbfb}}
        .pill{{display:inline-block; padding:2px 8px; border-radius:999px; background:#eef; border:1px solid #cde; font-size:12px}}
        .rowcount{{color:#666; font-size:13px; margin-left:8px}}
        .toolbar a{{margin-right:12px}}
        code{{font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace}}
      </style>
    </head>
    <body>
      <h2>Value Board — {esc(league)} <span class="pill">model={esc(model)}</span> <span class="pill">min_edge≥{esc(min_edge)}</span></h2>

      <form method="get" action="/offers/with_projections">
        <div>
          <label>League</label>
          <input name="league" value="{esc(league)}" />
        </div>
        <div>
          <label>Model</label>
          <input name="model" value="{esc(model)}" />
        </div>
        <div>
          <label>Min Edge</label>
          <input name="min_edge" type="number" step="0.1" value="{esc(min_edge)}" />
        </div>
        <div>
          <label>Limit</label>
          <input name="limit" type="number" min="1" max="5000" value="{int(limit)}" />
        </div>
        <div>
          <button type="submit">Apply</button>
        </div>
        <div style="margin-left:auto">
          <a href="/export/with_projections.csv?{q}">Download CSV</a>
          <span class="rowcount">{len(rows)} rows</span>
        </div>
      </form>
    """

    if not rows:
        return HTMLResponse(head + "<p>No rows meeting the filter.</p></body></html>")

    cols = ["player_name","team","opponent","prop","stat_name","threshold","projection","edge","last_updated","offer_id"]
    html = head + "<table><thead><tr>" + "".join(f"<th>{esc(c)}</th>" for c in cols) + "</tr></thead><tbody>"
    for r in rows:
        html += "<tr>" + "".join(f"<td><code>{esc(r.get(c,''))}</code></td>" for c in cols) + "</tr>"
    html += "</tbody></table></body></html>"
    return HTMLResponse(html)

# ----- CSV export
@app.get("/export/with_projections.csv")
def export_with_projections_csv(
    league: str = Query(..., description="cfb | nfl | ..."),
    model: str = Query("default"),
    min_edge: Optional[float] = Query(3.0, description="edge >= this value"),
    limit: int = Query(5000, ge=1, le=50000),
):
    sql = text("""
        SELECT
          p.league, p.offer_id, p.player_name, p.prop, p.stat_name, p.threshold,
          pr.projection, pr.model,
          (pr.projection - p.threshold) AS edge,
          p.team, p.opponent, p.kickoff_et, p.source, p.last_updated,
          COALESCE(p.created_at, p.last_updated) AS created_at
        FROM pick6_rows AS p
        LEFT JOIN projections AS pr
          ON pr.league = p.league
         AND pr.player_name = p.player_name
         AND pr.stat_name = p.stat_name
         AND pr.model = :model
        WHERE p.league = :league
        ORDER BY
          CASE WHEN pr.projection IS NULL THEN 1 ELSE 0 END ASC,
          (pr.projection - p.threshold) DESC,
          datetime(p.last_updated) DESC
        LIMIT :limit
    """)
    params = {"league": league.strip().lower(), "model": model.strip().lower(), "limit": int(limit)}
    with engine.begin() as conn:
        rows = [dict(r) for r in conn.execute(sql, params).mappings().all()]
    if min_edge is not None:
        rows = [r for r in rows if r["edge"] is not None and float(r["edge"]) >= float(min_edge)]

    cols = ["league","offer_id","player_name","team","opponent","prop","stat_name","threshold","projection","edge","kickoff_et","source","last_updated","created_at"]
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    content = buf.getvalue()
    fname = f"with_projections_{league}_{model}.csv"
    return Response(
        content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'}
    )

@app.get("/")
def root():
    return {"hint": "POST /pick6 with rows; GET /offers?league=cfb&limit=5", "health": "/health"}

# ----- Admin: rebuild corr -----
@app.post("/admin/rebuild-corr")
def admin_rebuild_corr(
    season: Optional[int] = Query(None),
    week: Optional[int] = Query(None),
    _: None = Depends(require_token),
):
    """
    Manually run the corr job (idempotent). Requires X-Token.
    """
    return run_corr_job(season=season, week=week, log=True)
