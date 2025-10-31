# file: app/main.py
import csv
import hashlib
import io
import json
import os
import pathlib
import json as _json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Literal, Optional, Set, Tuple

from fastapi import APIRouter, Body, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, ValidationError, validator
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

# Correlation: schema + job runner
from cfb_engine.corr_schema import ensure_corr_schema

# === Enrichment (from package) ===
from cfb_engine.enrich import enrich_team_opponent

from cfb_engine.jobs.cfbd_corr import run as run_corr_job

# Pick6 sink (schema + upsert)
from cfb_engine.pick6_sink import ensure_sink_schema, upsert_pick6_rows

# Projections sink + meta helpers (UPDATED)
from cfb_engine.projections_sink import (
    ensure_proj_schema,
    upsert_projections,
    ensure_player_meta_schema,   # NEW
    upsert_player_meta,          # NEW
)

# Correlation priors (centralized)
from cfb_engine.corr_priors import build_rho_matrix

# ---------- HELPERS ----------
from math import erf, sqrt


def canonical_offer_id(league: str, player_name: str, prop: str, threshold: float) -> str:
    t = f"{float(threshold):.3f}".rstrip("0").rstrip(".")
    return (
        f"{(league or '').strip().lower()}:"
        f"{(player_name or '').strip().lower()}:"
        f"{(prop or '').strip().lower()}:"
        f"{t}"
    )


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


def normalize_rows(
    raw_rows: Iterable[Dict[str, Any]], header_league: Optional[str]
) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for r in raw_rows:
        try:
            model = OfferIn(**r)
        except ValidationError:
            continue
        league = model.league or (header_league or "cfb").strip().lower()
        player_name = model.player_name
        prop = model.prop
        stat_name = model.stat_name
        try:
            threshold = float(model.threshold)
        except Exception:
            continue
        payload.append(
            {
                "offer_id": offer_key(player_name, prop, threshold),
                "raw_id": hash_row(
                    {
                        "player_name": player_name,
                        "prop": prop,
                        "stat_name": stat_name,
                        "threshold": threshold,
                        "league": league,
                    }
                ),
                "league": league,
                "market": prop,
                "stat_name": stat_name,
                "player_id": model.player_id,
                "player_name": player_name,
                "team": (model.team or ""),
                "opponent": (model.opponent or ""),
                "threshold": threshold,
                "line_type": model.line_type,
                "created_at": now_iso(),
            }
        )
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
    if os.getenv("API_TOKEN", "").strip() and (
        not x_token or x_token.strip() != os.getenv("API_TOKEN", "").strip()
    ):
        raise HTTPException(status_code=401, detail="Unauthorized (bad X-Token)")


# --- brains persistence helpers ---
def _deep_update(dst: dict, src: dict) -> dict:
    for k, v in (src or {}).items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def _prune_nones(x):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            pv = _prune_nones(v)
            if pv is not None:
                out[k] = pv
        return out
    if isinstance(x, list):
        out = []
        for v in x:
            pv = _prune_nones(v)
            if pv is not None:
                out.append(pv)
        return out
    return None if x is None else x


# --- Live sigma + Phi (fallbacks if brains is missing a key) ---
_SIGMA_FALLBACK = {
    "nfl": {"pass_yds": 45.0, "rush_yds": 18.0, "rec_yds": 22.0},
    "cfb": {"pass_yds": 52.0, "rush_yds": 21.0, "rec_yds": 25.0},
}


def sigma_for(league: str, stat_name: str) -> float:
    lg = (league or "").strip().lower()
    st = (stat_name or "").strip().lower()
    try:
        return float(_BRAINS.get("sigma", {}).get(lg, {}).get(st, _SIGMA_FALLBACK[lg][st]))
    except Exception:
        return float(_SIGMA_FALLBACK.get(lg, {}).get(st, 25.0))


def Phi(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


# ---------- ENV & ENGINE ----------
DB_PATH = os.getenv("DB_PATH", "./data/pick6.db")
os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
API_TOKEN = (os.getenv("API_TOKEN", "") or "").strip()

# brains.json path
_BRAINS_PATH = pathlib.Path(os.path.dirname(DB_PATH) or ".") / "brains.json"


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


_boot = ensure_unique_index(engine)
_corr_boot = ensure_corr_schema(engine)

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
    # NEW:
    team: Optional[str] = None
    game: Optional[str] = None

    @validator("league", pre=True, always=True)
    def _league_norm(cls, v):
        return (v or "").strip().lower() or None

    @validator("stat_name", "player_name", "model", "source", "team", "game", pre=True)
    def _strip(cls, v):
        return (str(v).strip() if v is not None else v)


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
    league: Optional[str] = Field(
        None, description="cfb | nfl | ... (fallbacks to X-League header or 'cfb')"
    )
    team: Optional[str] = ""
    opponent: Optional[str] = ""
    kickoff_et: Optional[str] = ""
    source: Optional[str] = None


# ---------- PROBABILITY + SIGMA ----------
_SQRT2 = sqrt(2.0)


def _phi(z: float) -> float:
    return 0.5 * (1.0 + erf(z / _SQRT2))


_SIGMA = {
    "nfl": {"pass_yds": 45.0, "rush_yds": 18.0, "rec_yds": 22.0},
    "cfb": {"pass_yds": 52.0, "rush_yds": 21.0, "rec_yds": 25.0},
}


def _prob_over_safe(league: str, stat_name: str, edge: float) -> Optional[float]:
    try:
        sig = float(sigma_for(league, stat_name))
    except Exception:
        return None
    if sig <= 0:
        return None
    return _phi(float(edge) / sig)


# ---------- APP ----------
app = FastAPI(title="CFB Engine Collector", version="0.8.8")

# ================== Brains Mini-Pack ==================
_BRAINS = {
    "sigma": {
        "nfl": {"pass_yds": 45.0, "rush_yds": 18.0, "rec_yds": 22.0},
        "cfb": {"pass_yds": 52.0, "rush_yds": 21.0, "rec_yds": 25.0},
    },
    "mgcm": {"3": 6.0, "4": None, "5": None, "6": 20.0},  # string keys
    "corr": {
        "mode": "positive_only",
        "rho_cap": 0.35,
        "shrink": 0.15,
        "draws": 3000,
        "max_from_team": 2,
    },
}


def _phi_brain(z: float) -> float:
    return _phi(z)


# ---------- Startup ----------
@app.on_event("startup")
def _init_sink_schema() -> None:
    ensure_sink_schema()                 # pick6
    ensure_proj_schema()                 # projections
    ensure_player_meta_schema(engine)    # NEW: player_meta table/indexes

    # Load brains.json if present
    try:
        if _BRAINS_PATH.exists():
            data = _json.loads(_BRAINS_PATH.read_text(encoding="utf-8"))
            _deep_update(_BRAINS, data)
    except Exception as e:
        print(f"[brains] load failed: {e}")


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
    cols = "season, week, team, opponent, market, corr_score, last_updated"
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
      WHERE {" AND ".join(where)}
      ORDER BY season DESC, week DESC, market
    """
    with engine.begin() as conn:
        rows = conn.execute(text(sql), params).mappings().all()
    return [CorrRow(**dict(r)) for r in rows]


@app.get("/corr/summary_smooth", response_model=List[CorrRowSmoothed])
def corr_summary_smooth(
    team: str,
    season: Optional[int] = Query(None),
    week: Optional[int] = Query(None),
    method: str = Query("ewma", regex="^(ewma|mean)$"),
    window: int = Query(4, ge=1, le=12),
    alpha: float = Query(0.6, ge=0.05, le=0.95),
):
    with engine.begin() as conn:
        if season is None:
            row = (
                conn.execute(
                    text("SELECT MAX(season) AS s FROM corr_factors WHERE team = :team"),
                    {"team": team},
                )
                .mappings()
                .one()
            )
            if not row or row["s"] is None:
                return []
            season = int(row["s"])

        if week is None:
            row = (
                conn.execute(
                    text(
                        "SELECT MAX(week) AS w FROM corr_factors WHERE team = :team AND season = :season"
                    ),
                    {"team": team, "season": season},
                )
                .mappings()
                .one()
            )
            if not row or row["w"] is None:
                return []
            week = int(row["w"])

        hist = (
            conn.execute(
                text("""
                SELECT week, market, corr_score, opponent, last_updated
                FROM corr_factors
                WHERE team = :team AND season = :season AND week <= :week
                ORDER BY week ASC
            """),
                {"team": team, "season": season, "week": week},
            )
            .mappings()
            .all()
        )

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
        corr_raw = (
            float(raw_row["corr_score"]) if raw_row and raw_row["corr_score"] is not None else None
        )
        opponent = (raw_row or rows[-1])["opponent"] or ""
        last_updated = (raw_row or rows[-1])["last_updated"]

        out.append(
            CorrRowSmoothed(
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
            )
        )

    out.sort(key=lambda r: (r.market, -float(r.corr_score_smooth)))
    return out


# ----- Pick6 sink endpoint -----
@app.post("/pick6")
def pick6_sink(
    rows: List[Pick6RowIn],
    request: Request,
    x_league: Optional[str] = Header(default=None, alias="X-League"),
):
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
        rec["offer_id"] = canonical_offer_id(
            league, rec["player_name"], rec["prop"], rec["threshold"]
        )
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
        rows = [
            dict(r)
            for r in conn.execute(sql, {"league": league.strip().lower(), "limit": int(limit)})
            .mappings()
            .all()
        ]

    def esc(s: Any) -> str:
        return (
            str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if s is not None
            else ""
        )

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

    cols = [
        "player_name",
        "prop",
        "stat_name",
        "threshold",
        "team",
        "opponent",
        "kickoff_et",
        "source",
        "last_updated",
        "offer_id",
    ]

    html = (
        head
        + "<table><thead><tr>"
        + "".join(f"<th>{esc(c)}</th>" for c in cols)
        + "</tr></thead><tbody>"
    )
    for r in rows:
        html += (
            "<tr>" + "".join(f"<td><code>{esc(r.get(c, ''))}</code></td>" for c in cols) + "</tr>"
        )
    html += "</tbody></table>"
    return HTMLResponse(html)


# ----- Projections sink endpoint (UPDATED with meta upsert) -----
@app.post("/projections")
def projections_sink(
    rows: List[ProjectionIn],
    x_league: Optional[str] = Header(default=None, alias="X-League"),
    x_model: Optional[str] = Header(default=None, alias="X-Model"),
):
    """
    Upsert projections. Also collects optional player meta (team/game) and persists to player_meta.
    """
    if not rows:
        return {"received": 0, "written": 0}
    to_write: List[Dict[str, Any]] = []
    meta_buf: List[Dict[str, Any]] = []

    for r in rows:
        league = (r.league or x_league or "cfb").strip().lower()
        model = (r.model or x_model or "default").strip().lower()
        rec = {
            "league": league,
            "player_name": r.player_name.strip(),
            "stat_name": r.stat_name.strip().lower(),
            "projection": float(r.projection),
            "model": model,
            "source": (r.source or "model").strip().lower(),
        }
        to_write.append(rec)

        # collect player_meta if provided
        t = (r.team or "").strip()
        g = (r.game or "").strip()
        if t or g:
            meta_buf.append(
                {
                    "league": league,
                    "player_name": r.player_name.strip(),
                    "team": t,
                    "game": g,
                }
            )

    written = upsert_projections(to_write)

    # dedupe meta rows & upsert (last non-empty wins)
    if meta_buf:
        dedup: Dict[Tuple[str, str], Dict[str, str]] = {}
        for m in meta_buf:
            key = (m["league"], m["player_name"])
            prev = dedup.get(key, {})
            dedup[key] = {
                "league": m["league"],
                "player_name": m["player_name"],
                "team": (m["team"] or prev.get("team") or ""),
                "game": (m["game"] or prev.get("game") or ""),
            }
        upsert_player_meta(list(dedup.values()))  # NEW signature (no engine)

    return {"received": len(rows), "written": int(written)}


# ----- Pick6 joined with projections (JSON typed) -----
@app.get("/pick6/with_projections", response_model=List[OfferWithProjOut])
def pick6_with_projections(
    league: str = Query(..., description="cfb | nfl | ..."),
    model: str = Query("default"),
    min_edge: Optional[float] = Query(
        None, description="Filter rows where (projection - threshold) >= min_edge"
    ),
    limit: int = Query(200, ge=1, le=1000),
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


# ----- Offers + projections (HTML board) -----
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

    lg = league.strip().lower()
    enrich_team_opponent(engine, rows, lg)

    for r in rows:
        sigma = sigma_for(lg, r["stat_name"])
        z = (float(r["projection"]) - float(r["threshold"])) / float(sigma)
        p = Phi(z)
        r["prob_over_pct"] = f"{p:.2%}" if p is not None else ""

    def esc(s: Any) -> str:
        return (
            str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if s is not None
            else ""
        )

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
          | <a href="/export/with_projections_plus_percent.csv?{q}">Download CSV (percent)</a>
          <span class="rowcount">{len(rows)} rows</span>
        </div>
      </form>
    """

    if not rows:
        return HTMLResponse(head + "<p>No rows meeting the filter.</p></body></html>")

    cols = [
        "player_name",
        "team",
        "opponent",
        "prop",
        "stat_name",
        "threshold",
        "projection",
        "edge",
        "prob_over_pct",
        "last_updated",
        "offer_id",
    ]
    html = (
        head
        + "<table><thead><tr>"
        + "".join(f"<th>{esc(c)}</th>" for c in cols)
        + "</tr></thead><tbody>"
    )
    for r in rows:
        html += (
            "<tr>" + "".join(f"<td><code>{esc(r.get(c, ''))}</code></td>" for c in cols) + "</tr>"
        )
    html += "</tbody></table></body></html>"
    return HTMLResponse(html)


# ----- CSV export (base) -----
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

    lg = league.strip().lower()
    enrich_team_opponent(engine, rows, lg)

    cols = [
        "league",
        "offer_id",
        "player_name",
        "team",
        "opponent",
        "prop",
        "stat_name",
        "threshold",
        "projection",
        "edge",
        "kickoff_et",
        "source",
        "last_updated",
        "created_at",
    ]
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
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ----- JSON Value Board -----
@app.get("/offers/with_projections.json")
def offers_with_projections_json(
    league: str = Query(..., description="cfb | nfl"),
    model: str = Query("default"),
    min_edge: float = Query(3.0, description="edge >= this value"),
    limit: int = Query(500, ge=1, le=5000),
    offset: int = Query(0, ge=0),
):
    """
    JSON version of the Value Board.
    Returns rows with computed `edge`, `edge_yards` (alias), and `prob_over`.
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
        LIMIT :limit OFFSET :offset
    """)
    params = {
        "league": league.strip().lower(),
        "model": model.strip().lower(),
        "limit": int(limit),
        "offset": int(offset),
    }
    with engine.begin() as conn:
        rows = [dict(r) for r in conn.execute(sql, params).mappings().all()]

    out = []
    lg = league.strip().lower()
    for r in rows:
        if r.get("projection") is None:
            continue
        edge = float(r["edge"])
        if edge < float(min_edge):
            continue
        sigma = sigma_for(lg, r["stat_name"])
        z = (float(r["projection"]) - float(r["threshold"])) / float(sigma)
        r["edge"] = edge
        r["edge_yards"] = edge
        r["prob_over"] = Phi(z)
        out.append(r)

    enrich_team_opponent(engine, out, lg)

    out.sort(key=lambda x: x["edge"], reverse=True)

    lim = int(limit)
    off = int(offset)
    has_more = len(out) == lim
    next_off = (off + len(out)) if has_more else None

    return {"rows": out, "limit": lim, "offset": off, "next_offset": next_off}


# ----- CSV with prob_over (+ percent alias) -----
@app.get("/export/with_projections_plus.csv")
def export_with_projections_plus_csv(
    league: str = Query(..., description="cfb | nfl"),
    model: str = Query("default"),
    min_edge: float = Query(3.0),
    limit: int = Query(5000, ge=1, le=50000),
    offset: int = Query(0, ge=0),
    prob_format: str = Query("decimal", regex="^(decimal|percent)$"),
):
    """
    Enhanced CSV export including prob_over and edge_yards alias.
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
        LIMIT :limit OFFSET :offset
    """)
    params = {
        "league": league.strip().lower(),
        "model": model.strip().lower(),
        "limit": int(limit),
        "offset": int(offset),
    }
    with engine.begin() as conn:
        rows = [dict(r) for r in conn.execute(sql, params).mappings().all()]

    lg = league.strip().lower()
    out = []
    for r in rows:
        if r.get("projection") is None:
            continue
        edge = float(r["edge"])
        if edge < float(min_edge):
            continue
        sigma = sigma_for(lg, r["stat_name"])
        z = (float(r["projection"]) - float(r["threshold"])) / float(sigma)
        r["edge"] = edge
        r["edge_yards"] = edge
        p = Phi(z)
        r["prob_over"] = f"{p:.2%}" if prob_format == "percent" else p
        out.append(r)

    enrich_team_opponent(engine, out, lg)

    cols = [
        "league",
        "offer_id",
        "player_name",
        "team",
        "opponent",
        "prop",
        "stat_name",
        "threshold",
        "projection",
        "edge",
        "edge_yards",
        "prob_over",
        "kickoff_et",
        "source",
        "last_updated",
        "created_at",
    ]

    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in out:
        w.writerow(r)
    content = buf.getvalue()
    fname = f"with_projections_plus_{league}_{model}.csv"
    return Response(
        content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/export/with_projections_plus_percent.csv")
def export_with_projections_plus_percent_csv(
    league: str = Query(..., description="cfb | nfl"),
    model: str = Query("default"),
    min_edge: float = Query(3.0),
    limit: int = Query(5000, ge=1, le=50000),
    offset: int = Query(0, ge=0),
):
    return export_with_projections_plus_csv(
        league=league,
        model=model,
        min_edge=min_edge,
        limit=limit,
        offset=offset,
        prob_format="percent",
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
    return run_corr_job(season=season, week=week, log=True)


# ----- EV Preview (simple Gaussian copula MC) -----
class _EVItem(BaseModel):
    player_name: str
    stat_name: Literal["pass_yds", "rush_yds", "rec_yds"]
    threshold: float
    projection: float
    sigma: Optional[float] = None
    team: Optional[str] = None
    opponent: Optional[str] = None


class _EVPreviewReq(BaseModel):
    league: Literal["nfl", "cfb"]
    k: Literal[3, 4, 5, 6]
    stake: float = 1.0
    items: List[_EVItem]


def _build_corr(items: List[Dict[str, Any]]) -> "np.ndarray":
    import numpy as np  # lazy

    RHO_CAP, SHRINK = 0.35, 0.15
    n = len(items)
    R = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            rho = 0.0
            if a.get("team") and b.get("team") and a["team"] == b["team"]:
                if {a["stat_name"], b["stat_name"]} == {"pass_yds", "rec_yds"}:
                    rho = max(rho, 0.20)
            if (
                a.get("team")
                and b.get("opponent")
                and a["team"] == b["opponent"]
                and b.get("team")
                and a.get("opponent")
                and b["team"] == a["opponent"]
                and a["stat_name"] == b["stat_name"] == "pass_yds"
            ):
                rho = max(rho, 0.15)
            rho = max(0.0, min(RHO_CAP, rho)) * (1.0 - SHRINK)
            R[i, j] = R[j, i] = rho
    w, V = np.linalg.eigh(R)
    w[w < 1e-6] = 1e-6
    return (V * w) @ V.T


def _p_all_hit(items: List[Dict[str, Any]]) -> float:
    import numpy as np

    DRAWS = 3000
    z = np.array([(it["projection"] - it["threshold"]) / it["sigma"] for it in items], dtype=float)
    R = _build_corr(items)
    L = np.linalg.cholesky(R)
    Z = L @ np.random.normal(size=(len(items), DRAWS))
    return float((Z.T > -z).all(axis=1).mean())


@app.post("/ev/preview")
def ev_preview(req: _EVPreviewReq):
    if req.k != len(req.items):
        raise HTTPException(status_code=400, detail="k must equal len(items)")
    league = req.league
    it_out: List[Dict[str, Any]] = []
    for it in req.items:
        sigma = it.sigma if it.sigma is not None else _SIGMA[league][it.stat_name]
        it_out.append(
            {
                "projection": float(it.projection),
                "threshold": float(it.threshold),
                "sigma": float(sigma),
                "team": (it.team or ""),
                "opponent": (it.opponent or ""),
                "stat_name": it.stat_name,
            }
        )
    p_all = _p_all_hit(it_out)
    mgcm_map = _BRAINS.get("mgcm", {})
    mgcm = mgcm_map.get(str(req.k), mgcm_map.get(req.k))
    ev_floor = (float(req.stake) * float(mgcm) * float(p_all)) if mgcm is not None else None
    return {"k": req.k, "p_all_hit": p_all, "mgcm": mgcm, "ev_floor": ev_floor}


# ----- Brains config -----
@app.get("/brains/config")
def brains_get_config():
    return _BRAINS


@app.post("/brains/config")
def brains_set_config(cfg: dict = Body(...)):
    global _BRAINS
    clean = _prune_nones(cfg or {})  # drop nulls before merging
    _deep_update(_BRAINS, clean)
    try:
        _BRAINS_PATH.write_text(_json.dumps(_BRAINS, indent=2, sort_keys=True), encoding="utf-8")
    except Exception as e:
        return {"ok": True, "brains": _BRAINS, "warn": f"persist failed: {e}"}
    return {"ok": True, "brains": _BRAINS}


# ----- EV Preview Plus (build_rho_matrix + optional team-cap enforcement) -----
class _EVItem2(BaseModel):
    player_name: str
    stat_name: Literal["pass_yds", "rush_yds", "rec_yds"]
    threshold: float
    projection: float
    sigma: Optional[float] = None
    team: Optional[str] = None
    opponent: Optional[str] = None


class _EVPreviewReq2(BaseModel):
    league: Literal["nfl", "cfb"]
    k: Literal[3, 4, 5, 6]
    stake: float = 1.0
    items: List[_EVItem2]
    draws: Optional[int] = None
    seed: Optional[int] = None
    corr_mode: Literal["positive_only", "off"] = "positive_only"
    rho_cap: Optional[float] = None
    shrink: Optional[float] = None
    enforce_team_limit: bool = True


@app.post("/ev/preview_plus")
def ev_preview_plus(req: _EVPreviewReq2):
    import numpy as np

    if req.k != len(req.items):
        raise HTTPException(400, detail="k must equal len(items)")

    sig = _BRAINS["sigma"][req.league]
    corr_cfg = dict(_BRAINS.get("corr", {}))
    corr_cfg["mode"] = req.corr_mode or corr_cfg.get("mode", "positive_only")
    if req.rho_cap is not None:
        corr_cfg["rho_cap"] = float(req.rho_cap)
    if req.shrink is not None:
        corr_cfg["shrink"] = float(req.shrink)

    items: List[dict] = []
    marginals: List[float] = []
    for it in req.items:
        sigma = float(it.sigma) if it.sigma is not None else float(sig[it.stat_name])
        z = (float(it.projection) - float(it.threshold)) / sigma
        marginals.append(_phi(z))
        items.append(
            {
                "projection": float(it.projection),
                "threshold": float(it.threshold),
                "sigma": sigma,
                "team": (it.team or ""),
                "opponent": (it.opponent or ""),
                "stat_name": it.stat_name,
            }
        )

    team_counts: Dict[str, int] = {}
    for it in items:
        t = (it.get("team") or "").upper()
        if t:
            team_counts[t] = team_counts.get(t, 0) + 1
    max_from_team = int(corr_cfg.get("max_from_team", 2))
    ok = all(c <= max_from_team for c in team_counts.values())
    k = len(items)

    def _edge_of(it: dict) -> float:
        try:
            return float(it.get("projection", 0.0)) - float(it.get("threshold", 0.0))
        except Exception:
            return 0.0

    dropped: List[dict] = []
    if bool(getattr(req, "enforce_team_limit", False)):
        items_sorted = sorted(items, key=_edge_of, reverse=True)
        kept, per_team = [], {}
        for it in items_sorted:
            t = (it.get("team") or "").upper()
            per_team[t] = per_team.get(t, 0)
            if per_team[t] < max_from_team:
                kept.append(it)
                per_team[t] += 1
            else:
                dropped.append(it)
        items = kept
        team_counts = {}
        for it in items:
            t = (it.get("team") or "").upper()
            team_counts[t] = team_counts.get(t, 0) + 1
        ok = all(v <= max_from_team for v in team_counts.values())
        k = len(items)
        marginals = []
        for it in items:
            sigma = float(it["sigma"])
            z = (float(it["projection"]) - float(it["threshold"])) / sigma
            marginals.append(_phi(z))

    if k == 0:
        mgcm_map = _BRAINS.get("mgcm", {})
        mgcm = mgcm_map.get("0", mgcm_map.get(0))
        ev_floor = 0.0 if mgcm else None
        return {
            "k": 0,
            "league": req.league,
            "p_all_hit": 0.0,
            "stderr": 0.0,
            "mgcm": mgcm,
            "ev_floor": ev_floor,
            "marginals": [],
            "corr": {
                **corr_cfg,
                "draws": int(req.draws or corr_cfg.get("draws", 3000)),
                "rho_summary": {"max": 0.0, "mean": 0.0},
            },
            "team_limit": {"max_from_team": max_from_team, "team_counts": team_counts, "ok": bool(ok)},
            "dropped": dropped,
        }

    rho_pack = build_rho_matrix(items, corr_cfg)
    rho_mat = rho_pack["rho"]
    rho_summary = rho_pack["summary"]

    draws = int(req.draws or corr_cfg.get("draws", 3000))
    seed = req.seed

    if seed is not None:
        np.random.seed(int(seed))
    half = max(draws // 2, 1)
    Z0 = np.random.normal(size=(k, half))
    Z1 = -Z0
    Z = np.concatenate([Z0, Z1], axis=1)
    L = np.linalg.cholesky(rho_mat)
    Zc = L @ Z

    import numpy as _np
    z_cut = _np.array([(it["projection"] - it["threshold"]) / it["sigma"] for it in items], dtype=float)
    hits = (Zc.T > -z_cut).all(axis=1)
    p_all = float(hits.mean())
    eff_draws = Zc.shape[1]
    stderr = float(_np.sqrt(max(p_all * (1.0 - p_all), 1e-12) / eff_draws))

    mgcm_map = _BRAINS.get("mgcm", {})
    mgcm = mgcm_map.get(str(k), mgcm_map.get(k))
    ev_floor = (float(req.stake) * float(mgcm) * float(p_all)) if mgcm is not None else None

    return {
        "k": k,
        "league": req.league,
        "p_all_hit": float(p_all),
        "stderr": float(stderr),
        "mgcm": mgcm,
        "ev_floor": ev_floor,
        "marginals": [float(x) for x in marginals],
        "corr": {**corr_cfg, "draws": draws, "rho_summary": rho_summary},
        "team_limit": {"max_from_team": max_from_team, "team_counts": team_counts, "ok": bool(ok)},
        "dropped": dropped if getattr(req, "enforce_team_limit", False) else [],
    }


# ----- Admin: quick QA for missing joins/enrichment -----
admin = APIRouter()

@admin.get("/admin/join-misses")
def admin_join_misses(
    league: str,
    model: str = "default",
    limit: int = 200
):
    sql = text("""
      SELECT
        p.player_name, p.team, p.opponent, p.prop, p.stat_name, p.threshold,
        pr.projection, p.last_updated
      FROM pick6_rows p
      LEFT JOIN projections pr
        ON pr.league = p.league
       AND pr.player_name = p.player_name
       AND pr.stat_name = p.stat_name
       AND pr.model = :model
      WHERE p.league = :league
        AND (pr.projection IS NULL OR p.team = '' OR p.opponent = '')
      ORDER BY
        (CASE WHEN pr.projection IS NULL THEN 0 ELSE 1 END) ASC,
        datetime(p.last_updated) DESC
      LIMIT :limit
    """)
    params = {
        "league": (league or "").strip().lower(),
        "model": (model or "").strip().lower(),
        "limit": int(limit),
    }
    with engine.begin() as conn:
        rows = [dict(r) for r in conn.execute(sql, params).mappings().all()]
    missing_proj = sum(1 for r in rows if r["projection"] is None)
    missing_team = sum(1 for r in rows if not (r["team"] or "").strip())
    missing_opp = sum(1 for r in rows if not (r["opponent"] or "").strip())
    return {
        "counts": {
            "missing_projection": missing_proj,
            "missing_team": missing_team,
            "missing_opponent": missing_opp,
        },
        "rows": rows,
    }

# register admin router
app.include_router(admin)
