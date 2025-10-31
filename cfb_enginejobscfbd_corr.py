# cfb_engine/jobs/cfbd_corr.py
from __future__ import annotations
import os, json, math
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple, Optional

import requests
from sqlalchemy import create_engine, text, event
from sqlalchemy.engine import Engine

from cfb_engine.corr_schema import ensure_corr_schema

CFBD_BASE = "https://api.collegefootballdata.com"
DB_PATH = os.getenv("DB_PATH", "./data/pick6.db")
CFBD_API_KEY = (os.getenv("CFBD_API_KEY") or "").strip()
DEFAULT_TIMEOUT = 20

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

def _engine() -> Engine:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    engine = create_engine(
        f"sqlite:///{DB_PATH}",
        connect_args={"check_same_thread": False, "timeout": 15},
        future=True,
    )
    def _pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()
    event.listen(engine, "connect", _pragmas)
    return engine

def _hdrs() -> Dict[str, str]:
    h = {"Accept": "application/json"}
    if CFBD_API_KEY:
        h["Authorization"] = f"Bearer {CFBD_API_KEY}"
    return h

def _get(path: str, params: Dict[str, Any]) -> Any:
    url = f"{CFBD_BASE}{path}"
    r = requests.get(url, headers=_hdrs(), params=params, timeout=DEFAULT_TIMEOUT)
    r.raise_for_status()
    return r.json()

# ---------- CFBD pulls (free-tier friendly) ----------
def fetch_schedule(year: int, week: Optional[int]) -> List[Dict[str, Any]]:
    params = {"year": year, "division": "fbs", "seasonType": "regular"}
    if week:
        params["week"] = int(week)
    return _get("/games", params)

def infer_current_week(year: int) -> int:
    try:
        games = fetch_schedule(year, None)
        weeks = sorted({g.get("week") for g in games if (g.get("season_type") or g.get("seasonType") or "regular") == "regular" and g.get("week")})
        return weeks[-1] if weeks else 1
    except Exception:
        return 1

def fetch_team_stats_basic(year: int) -> List[Dict[str, Any]]:
    try:
        return _get("/stats/season", {"year": year})
    except Exception:
        return []

def fetch_team_stats_advanced(year: int) -> List[Dict[str, Any]]:
    try:
        return _get("/stats/season/advanced", {"year": year})
    except Exception:
        return []

# ---------- features ----------
def zscores(values: Dict[str, Optional[float]]) -> Dict[str, float]:
    xs = [v for v in values.values() if isinstance(v, (int, float))]
    if not xs:
        return {k: 0.0 for k in values}
    mu = sum(xs) / len(xs)
    var = sum((v - mu) ** 2 for v in xs) / max(1, (len(xs) - 1))
    sd = (var ** 0.5) if var > 0 else 1.0
    return {k: ((v - mu) / sd if isinstance(v, (int, float)) else 0.0) for k, v in values.items()}

def clamp01(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))

def team_key(name: str) -> str:
    return (name or "").strip()

def build_team_featurebook(
    year: int,
    basic: List[Dict[str, Any]],
    adv:   List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    feat: Dict[str, Dict[str, float]] = {}

    o_pass_raw, o_rush_raw, d_pass_raw, d_rush_raw, pace_raw = {}, {}, {}, {}, {}

    for row in adv or []:
        t = team_key(row.get("team", ""))
        if not t:
            continue
        off = row.get("offense") or {}
        deo = row.get("defense") or {}
        op = (off.get("passing") or {})
        oru = (off.get("rushing") or {})
        dp = (deo.get("passing") or {})
        dru = (deo.get("rushing") or {})
        o_pass_raw[t] = (op.get("successRate") or op.get("ppa"))
        o_rush_raw[t] = (oru.get("successRate") or oru.get("ppa"))
        d_pass_raw[t] = (dp.get("successRate") or dp.get("ppa"))
        d_rush_raw[t] = (dru.get("successRate") or dru.get("ppa"))
        pace_raw[t]   = (off.get("playsPerGame") or off.get("pace") or 0.0)

    basic_by_team: Dict[str, Dict[str, float]] = {}
    for row in basic or []:
        t = team_key(row.get("team", ""))
        if not t:
            continue
        sname = (row.get("statName") or "").strip()
        try:
            sval = float(row.get("statValue"))
        except Exception:
            continue
        basic_by_team.setdefault(t, {})[sname] = sval

    for t, stats in basic_by_team.items():
        if t not in o_pass_raw or o_pass_raw[t] in (None, 0):
            yards = stats.get("netPassingYards") or stats.get("passingYards")
            atts  = stats.get("passingAttempts") or stats.get("passAttempts")
            if yards and atts and atts > 0:
                o_pass_raw[t] = yards / atts
        if t not in o_rush_raw or o_rush_raw[t] in (None, 0):
            ry = stats.get("rushingYards"); ra = stats.get("rushingAttempts")
            if ry and ra and ra > 0:
                o_rush_raw[t] = ry / ra
        if t not in pace_raw or not pace_raw[t]:
            plays = stats.get("plays"); games = stats.get("games")
            if plays and games and games > 0:
                pace_raw[t] = plays / games

    o_pass_z = zscores(o_pass_raw)
    o_rush_z = zscores(o_rush_raw)
    d_pass_z = zscores(d_pass_raw)
    d_rush_z = zscores(d_rush_raw)
    pace_z   = zscores(pace_raw)

    keys = set().union(o_pass_z, o_rush_z, d_pass_z, d_rush_z, pace_z)
    for t in keys:
        feat[t] = {
            "o_pass_z": o_pass_z.get(t, 0.0),
            "o_rush_z": o_rush_z.get(t, 0.0),
            "d_pass_z": d_pass_z.get(t, 0.0),
            "d_rush_z": d_rush_z.get(t, 0.0),
            "pace_z":   pace_z.get(t, 0.0),
        }
    return feat

def score_market(team_f: Dict[str, float], opp_f: Dict[str, float], market: str):
    w = {"o": 0.4, "d": 0.4, "pace": 0.2}
    if market == "pass_yds":
        o = team_f.get("o_pass_z", 0.0)
        d_allow = -opp_f.get("d_pass_z", 0.0)
    elif market == "rush_yds":
        o = team_f.get("o_rush_z", 0.0)
        d_allow = -opp_f.get("d_rush_z", 0.0)
    elif market == "rec_yds":
        o = team_f.get("o_pass_z", 0.0) * 0.8
        d_allow = -opp_f.get("d_pass_z", 0.0) * 0.8
        w = {"o": 0.45, "d": 0.45, "pace": 0.10}
    else:
        return 0.0, {"weights": w, "features": {}, "note": "unknown market"}

    pace = (team_f.get("pace_z", 0.0) + opp_f.get("pace_z", 0.0)) / 2.0
    raw = w["o"] * o + w["d"] * d_allow + w["pace"] * pace
    score = clamp01(math.tanh(raw))
    feat = {"weights": w, "features": {"team_o": o, "opp_d_allow": d_allow, "pace": pace}, "raw": raw}
    return score, feat

def compute_corr_for_week(year: int, week: int, log: bool = True) -> Dict[str, Any]:
    sched = fetch_schedule(year, week)
    basic = fetch_team_stats_basic(year)
    adv   = fetch_team_stats_advanced(year)
    featbook = build_team_featurebook(year, basic, adv)

    pairs: List[Tuple[str, str]] = []
    for g in sched:
        home = team_key(g.get("home_team", "") or g.get("homeTeam", ""))
        away = team_key(g.get("away_team", "") or g.get("awayTeam", ""))
        if not home or not away:
            continue
        pairs.append((home, away))
        pairs.append((away, home))

    rows: List[Dict[str, Any]] = []
    for team, opp in pairs:
        tf = featbook.get(team, {})
        of = featbook.get(opp, {})
        for market in ("pass_yds", "rush_yds", "rec_yds"):
            score, feat = score_market(tf, of, market)
            rows.append({
                "season": year,
                "week": week,
                "team": team,
                "opponent": opp,
                "market": market,
                "corr_score": float(score),
                "feature_json": json.dumps(feat, separators=(",", ":")),
                "last_updated": now_iso(),
            })
    if log:
        print(f"[corr] computed {len(rows)} rows for {year} wk{week}")
    return {"rows": rows, "teams": len({r['team'] for r in rows})}

def upsert_corr_rows(engine: Engine, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    stmt = text("""
        INSERT INTO corr_factors (
          season, week, team, opponent, market, corr_score, feature_json, last_updated
        )
        VALUES (
          :season, :week, :team, :opponent, :market, :corr_score, :feature_json, :last_updated
        )
        ON CONFLICT(season, week, team, market) DO UPDATE SET
          opponent = excluded.opponent,
          corr_score = excluded.corr_score,
          feature_json = excluded.feature_json,
          last_updated = excluded.last_updated
    """)
    with engine.begin() as conn:
        conn.execute(stmt, rows)
        n = conn.execute(text("SELECT changes() AS n")).mappings().one()["n"]
        return int(n or 0)

def run(season: Optional[int] = None, week: Optional[int] = None, log: bool = True) -> Dict[str, Any]:
    engine = _engine()
    ensure_corr_schema(engine)
    year = int(season or datetime.now().year)
    wk = int(week or infer_current_week(year))
    res = compute_corr_for_week(year, wk, log=log)
    n = upsert_corr_rows(engine, res["rows"])
    if log:
        print(f"[corr] upserted={n}")
    return {"season": year, "week": wk, "upserted": n, "teams": res["teams"]}

if __name__ == "__main__":
    s = os.getenv("CORR_SEASON")
    w = os.getenv("CORR_WEEK")
    season = int(s) if s and s.isdigit() else None
    week   = int(w) if w and w.isdigit() else None
    out = run(season=season, week=week, log=True)
    print(json.dumps(out, indent=2))
