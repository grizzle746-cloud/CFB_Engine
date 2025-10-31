# cfb_engine/jobs/cfbd_corr.py
from __future__ import annotations

import os, json, math
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple, Optional

import requests
from sqlalchemy import create_engine, text, event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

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


# -------- CFBD pulls (free-tier friendly) --------

def fetch_schedule(year: int, week: Optional[int]) -> List[Dict[str, Any]]:
    """
    /games supports (year, week, division, seasonType)
    We request FBS regular season; week optional.
    """
    params = {"year": year, "division": "fbs", "seasonType": "regular"}
    if week:
        params["week"] = int(week)
    return _get("/games", params)


def infer_current_week(year: int) -> int:
    """Pick the latest regular-season week with at least one game."""
    try:
        games = fetch_schedule(year, None)
        weeks = sorted({
            g.get("week")
            for g in games
            if (g.get("season_type") or g.get("seasonType") or "regular") == "regular" and g.get("week")
        })
        return weeks[-1] if weeks else 1
    except Exception:
        return 1


def fetch_team_stats_basic(year: int) -> List[Dict[str, Any]]:
    """Basic season stats per team."""
    try:
        return _get("/stats/season", {"year": year})
    except Exception:
        return []


def fetch_team_stats_advanced(year: int) -> List[Dict[str, Any]]:
    """Advanced season stats per team (ppa, successRate, pace)."""
    try:
        return _get("/stats/season/advanced", {"year": year})
    except Exception:
        return []


# -------- Feature engineering --------

def zscores(values: Dict[str, Optional[float]]) -> Dict[str, float]:
    xs = [v for v in values.values() if isinstance(v, (int, float))]
    if not xs:
        return {k: 0.0 for k in values}
    mu = sum(xs) / len(xs)
    var = sum((v - mu) ** 2 for v in xs) / max(1, (len(xs) - 1))
    sd = math.sqrt(var) if var > 0 else 1.0
    return {k: ((v - mu) / sd if isinstance(v, (int, float)) else 0.0) for k, v in values.items()}


def clamp01(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def team_key(name: str) -> str:
    return (name or "").strip()


def build_team_featurebook(
    year: int,
    basic: List[Dict[str, Any]],
    adv: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """
    Returns per-team features:
      o_pass_z, o_rush_z, d_pass_z, d_rush_z, pace_z
    """
    feat: Dict[str, Dict[str, float]] = {}

    o_pass_raw, o_rush_raw, d_pass_raw, d_rush_raw, pace_raw = {}, {}, {}, {}, {}

    # Prefer advanced (successRate or ppa)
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
        pace_raw[t] = (off.get("playsPerGame") or off.get("pace") or 0.0)

    # Fallbacks from basic where missing (very rough)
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
            atts = stats.get("passingAttempts") or stats.get("passAttempts")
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

    for t in set().union(o_pass_z, o_rush_z, d_pass_z, d_rush_z, pace_z):
        feat[t] = {
            "o_pass_z": o_pass_z.get(t, 0.0),
            "o_rush_z": o_rush_z.get(t, 0.0),
            "d_pass_z": d_pass_z.get(t, 0.0),  # bigger = tougher defense
            "d_rush_z": d_rush_z.get(t, 0.0),
            "pace_z":   pace_z.get(t, 0.0),
        }
    return feat


def score_market(team_f: Dict[str, float], opp_f: Dict[str, float], market: str) -> Tuple[float, Dict[str, Any]]:
    """
    Produce a [-1..+1] score. Interpret defense z as toughness → invert to allowance.
    """
    w = {"o": 0.4, "d": 0.4, "pace": 0.2}
    if market == "pass_yds":
        o = team_f.get("o_pass_z", 0.0)
        d_allow = -opp_f.get("d_pass_z", 0.0)
    elif market == "rush_yds":
        o = team_f.get("o_rush_z", 0.0)
        d_allow = -opp_f.get("d_rush_z", 0.0)
    elif market == "rec_yds":
        # proxy from passing
        o = team_f.get("o_pass_z", 0.0) * 0.8
        d_allow = -opp_f.get("d_pass_z", 0.0) * 0.8
        w = {"o": 0.45, "d": 0.45, "pace": 0.10}
    else:
        return 0.0, {"weights": w, "features": {}, "note": "unknown market"}

    pace = (team_f.get("pace_z", 0.0) + opp_f.get("pace_z", 0.0)) / 2.0
    raw = w["o"] * o + w["d"] * d_allow + w["pace"] * pace
    score = clamp01(math.tanh(raw))  # squashed for safety

    feat = {
        "weights": w,
        "features": {"team_o": o, "opp_d_allow": d_allow, "pace": pace},
        "raw": raw,
    }
    return score, feat


def compute_corr_for_week(year: int, week: int, log: bool = True) -> Dict[str, Any]:
    """
    Pull schedule (FBS, week), team stats (season-to-date), compute per-team factors.
    """
    sched = fetch_schedule(year, week)
    basic = fetch_team_stats_basic(year)
    adv   = fetch_team_stats_advanced(year)

    featbook = build_team_featurebook(year, basic, adv)

    # Build game pairs (both directions)
    pairs: List[Tuple[str, str]] = []
    for g in sched:
        home = team_key(g.get("home_team", "") or g.get("homeTeam", ""))
        away = team_key(g.get("away_team", "") or g.get("awayTeam", ""))
        if not home or not away:
            continue
        pairs.append((home, away))
        pairs.append((away, home))

    # Filter: keep only (team, opp) if we have features for BOTH (most FCS drops out)
    filtered = [(t, o) for (t, o) in pairs if t in featbook and o in featbook]
    if log:
        try:
            print(f"[corr] filtered pairs {len(set(t for t, _ in filtered))}/{len(set(t for t, _ in pairs))} using featurebook")
        except Exception:
            print(f"[corr] filtered pairs {len(filtered)}/{len(pairs)} using featurebook")

    rows: List[Dict[str, Any]] = []
    for team, opp in filtered:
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


# -------- Robust, idempotent upsert --------

def _dedup_corr_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicate per (season, week, team, market) within the batch.
    """
    dedup: Dict[Tuple[int, int, str, str], Dict[str, Any]] = {}
    for r in rows or []:
        k = (int(r["season"]), int(r["week"]), str(r["team"]), str(r["market"]))
        dedup[k] = r  # last wins
    return list(dedup.values())


def upsert_corr_rows(engine: Engine, rows: List[Dict[str, Any]]) -> int:
    """
    1) Dedup batch by (season, week, team, market).
    2) Try ON CONFLICT DO UPDATE (preferred).
    3) On IntegrityError, fallback to INSERT OR REPLACE for that chunk.
    """
    if not rows:
        return 0

    rows = _dedup_corr_rows(rows)

    UPSERT_SQL = """
    INSERT INTO corr_factors (
      season, week, team, opponent, market, corr_score, feature_json, last_updated
    ) VALUES (
      :season, :week, :team, :opponent, :market, :corr_score, :feature_json, :last_updated
    )
    ON CONFLICT(season, week, team, market)
    DO UPDATE SET
      opponent     = excluded.opponent,
      corr_score   = excluded.corr_score,
      feature_json = excluded.feature_json,
      last_updated = excluded.last_updated
    """

    REPLACE_SQL = """
    INSERT OR REPLACE INTO corr_factors (
      season, week, team, opponent, market, corr_score, feature_json, last_updated
    ) VALUES (
      :season, :week, :team, :opponent, :market, :corr_score, :feature_json, :last_updated
    )
    """

    CHUNK = 200
    total_changes = 0

    with engine.begin() as conn:
        for i in range(0, len(rows), CHUNK):
            chunk = rows[i:i + CHUNK]
            try:
                conn.exec_driver_sql(UPSERT_SQL, chunk)
            except IntegrityError:
                conn.exec_driver_sql(REPLACE_SQL, chunk)
            total_changes += int(conn.execute(text("SELECT changes() AS n")).mappings().one()["n"] or 0)

    return total_changes


# -------- Orchestrator --------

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
    week = int(w) if w and w.isdigit() else None
    out = run(season=season, week=week, log=True)
    print(json.dumps(out, indent=2))
