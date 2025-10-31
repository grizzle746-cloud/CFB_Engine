import json
import os
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List

from sqlalchemy import text
from sqlalchemy.engine import Engine

# ---------------- schema ----------------
PLAYER_META_SQL = """
CREATE TABLE IF NOT EXISTS player_meta (
  league TEXT NOT NULL,
  player_name TEXT NOT NULL,
  team TEXT,
  game TEXT,
  last_updated TEXT NOT NULL,
  PRIMARY KEY (league, player_name)
);
"""


def ensure_player_meta_schema(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.exec_driver_sql(PLAYER_META_SQL)


def upsert_player_meta(engine: Engine, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    sql = text("""
      INSERT INTO player_meta (league, player_name, team, game, last_updated)
      VALUES (:league, :player_name, :team, :game, :last_updated)
      ON CONFLICT(league, player_name) DO UPDATE SET
        team = COALESCE(excluded.team, player_meta.team),
        game = COALESCE(excluded.game, player_meta.game),
        last_updated = excluded.last_updated
    """)
    n = 0
    with engine.begin() as conn:
        for r in rows:
            conn.execute(sql, r)
            n += 1
    return n


# ---------------- parsing ----------------
# supports "@", "vs/v", "at", and various dashes
_GAME_SPLIT = re.compile(r"\s*(?:@|\bvs\.?\b|\bv\.?\b|\bat\b|–|—|-)\s*", re.IGNORECASE)


def _clean_team_token(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"\([^)]*\)", "", s)  # strip "(#7)" "(12-1)"
    s = s.split(",", 1)[0]  # strip ", City ST"
    return re.sub(r"\s+", " ", s).strip()


def _opponent_from_game(team: str, game: str) -> str:
    if not team or not game:
        return ""
    parts = _GAME_SPLIT.split(game)
    if len(parts) != 2:
        return ""
    a, b = _clean_team_token(parts[0]), _clean_team_token(parts[1])
    t = _clean_team_token(team)
    tl, al, bl = t.lower(), a.lower(), b.lower()
    # first try explicit match/containment
    if tl == al or al in tl or tl in al:
        return b
    if tl == bl or bl in tl or tl in bl:
        return a
    # robust fallback: pick the "other" side
    return b


# ---------------- CFBD fallback ----------------
_CFBD_CACHE: Dict[tuple, list] = {}


def _cfbd_fetch_schedule(team: str, year: int) -> list:
    key = (team.lower(), year)
    if key in _CFBD_CACHE:
        return _CFBD_CACHE[key]
    api = (os.environ.get("CFBD_API_KEY") or "").strip()
    if not api:
        _CFBD_CACHE[key] = []
        return []
    params = urllib.parse.urlencode({"year": year, "team": team})
    url = f"https://api.collegefootballdata.com/games?{params}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api}"})
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            _CFBD_CACHE[key] = data
            return data
    except Exception:
        _CFBD_CACHE[key] = []
        return []


def _opponent_from_cfbd(team: str, kickoff_et: str) -> str:
    try:
        if not team or not kickoff_et:
            return ""
        dt = datetime.strptime(kickoff_et[:10], "%Y-%m-%d")
        sched = _cfbd_fetch_schedule(team, dt.year)
        if not sched:
            return ""

        def _iso(s):
            try:
                return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
            except Exception:
                return None

        tgt = datetime(dt.year, dt.month, dt.day)
        best, best_diff = None, None
        for g in sched:
            sd = g.get("start_date") or g.get("startDate") or ""
            d = _iso(sd)
            if not d:
                continue
            diff = abs((d.replace(tzinfo=None) - tgt).total_seconds())
            if best is None or diff < best_diff:
                best, best_diff = g, diff
        if not best:
            return ""
        home, away = best.get("home_team", ""), best.get("away_team", "")
        if home and away:
            if team.lower() == home.lower():
                return away
            if team.lower() == away.lower():
                return home
        return ""
    except Exception:
        return ""


# ---------------- meta load ----------------
def _load_player_meta(engine: Engine, league: str) -> Dict[str, Dict[str, str]]:
    with engine.begin() as conn:
        rows = (
            conn.exec_driver_sql(
                "SELECT player_name, team, game FROM player_meta WHERE league = ?", (league,)
            )
            .mappings()
            .all()
        )
    return {
        r["player_name"]: {"team": r.get("team") or "", "game": r.get("game") or ""} for r in rows
    }


# ---------------- enrich main ----------------
def enrich_team_opponent(engine: Engine, rows: List[Dict[str, Any]], league: str) -> None:
    """In-place: fill team/opponent using player_meta, CFBD by kickoff date,
    then in-slate and meta-majority propagation."""
    meta = _load_player_meta(engine, league)

    # Pass 1 — per-row
    for r in rows:
        if not r:
            continue
        team = (r.get("team") or "").strip()
        opp = (r.get("opponent") or "").strip()
        if team and opp:
            continue
        m = meta.get(r.get("player_name", ""))
        if not team and m and m.get("team"):
            team = m["team"]
            r["team"] = team
        if not opp and m and m.get("game"):
            g = _opponent_from_game(team, m["game"])
            if g:
                r["opponent"] = g
                opp = g
        if not opp and team and (r.get("kickoff_et") or ""):
            g = _opponent_from_cfbd(team, r["kickoff_et"])
            if g:
                r["opponent"] = g

    # Build signals
    by_team_rows, by_team_meta = defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        t = (r.get("team") or "").strip()
        o = (r.get("opponent") or "").strip()
        if t and o:
            by_team_rows[t][o] += 1
    for m in meta.values():
        t = (m.get("team") or "").strip()
        g = (m.get("game") or "").strip()
        if t and g:
            o = _opponent_from_game(t, g)
            if o:
                by_team_meta[t][o] += 1

    # Pass 2a — in-slate propagation (>=1 signal)
    for r in rows:
        t = (r.get("team") or "").strip()
        o = (r.get("opponent") or "").strip()
        if t and not o and by_team_rows.get(t):
            opp, _ = max(by_team_rows[t].items(), key=lambda kv: kv[1])
            r["opponent"] = opp

    # Pass 2b — meta-majority fallback (>=1 signal)
    for r in rows:
        t = (r.get("team") or "").strip()
        o = (r.get("opponent") or "").strip()
        if t and not o and by_team_meta.get(t):
            opp, _ = max(by_team_meta[t].items(), key=lambda kv: kv[1])
            r["opponent"] = opp
