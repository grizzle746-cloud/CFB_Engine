#!/usr/bin/env python3
# convert_pick6_v3.py — robust DK Pick6 capture -> engine menu (JSON)
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path


def iso_or_blank(s):
    if not s:
        return ""
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).isoformat()
    except Exception:
        return str(s)


def first(*vals):
    for v in vals:
        if v not in (None, "", [], {}):
            return v
    return None


STAT_MAP = {
    "passing yards": "pass_yds",
    "rushing yards": "rush_yds",
    "receiving yards": "rec_yds",
    "receptions": "rec",
    "completions": "pass_cmp",
    "passing attempts": "pass_att",
    "rushing attempts": "rush_att",
    "passing touchdowns": "pass_td",
    "rushing touchdowns": "rush_td",
    "receiving touchdowns": "rec_td",
    "interceptions": "pass_int",
    "pass + rush yards": "pass_rush_yds",
    "rush + rec yards": "rush_rec_yds",
}


def norm_stat(cat):
    if not cat:
        return ""
    c = str(cat).strip().lower()
    return STAT_MAP.get(c, re.sub(r"[^a-z0-9_]+", "_", c).strip("_"))


def dig(d, *path):
    """walk nested dict/list by keys/indices where present; return None if missing"""
    cur = d
    for k in path:
        if (
            isinstance(cur, dict)
            and k in cur
            or isinstance(cur, list)
            and isinstance(k, int)
            and 0 <= k < len(cur)
        ):
            cur = cur[k]
        else:
            return None
    return cur


def extract_player_and_event(root, pickable=None, market=None):
    """
    Try many common shapes to find player {name, teamAbbreviation} and event {startTimeEt/opponentAbbreviation}
    Works whether info sits on pickable, market, or sibling objects.
    """
    p = {}
    # Try pickable-first
    for cand in (
        dig(pickable or {}, "player"),
        dig(pickable or {}, "pickablePlayer"),
        dig(pickable or {}, "pickable", "player"),
        dig(pickable or {}, "athlete"),
        dig(pickable or {}, "entity", "player"),
    ):
        if isinstance(cand, dict) and cand:
            p = cand
            break
    # Fallbacks from market-side
    if not p:
        for cand in (
            dig(market or {}, "player"),
            dig(market or {}, "pickablePlayer"),
            dig(market or {}, "athlete"),
        ):
            if isinstance(cand, dict) and cand:
                p = cand
                break
    # As a last resort, scan for a dict with a plausible name key
    if not p:
        for key in ("player", "athlete", "entity", "competitor"):
            cand = dig(root, key)
            if isinstance(cand, dict) and first(
                cand.get("name"), cand.get("displayName"), cand.get("fullName")
            ):
                p = cand
                break

    # Event try
    e = {}
    for cand in (
        dig(pickable or {}, "event"),
        dig(pickable or {}, "game"),
        dig(pickable or {}, "pickableEvent"),
        dig(pickable or {}, "eventInfo"),
    ):
        if isinstance(cand, dict) and cand:
            e = cand
            break
    if not e:
        for cand in (
            dig(market or {}, "event"),
            dig(market or {}, "game"),
            dig(market or {}, "pickableEvent"),
        ):
            if isinstance(cand, dict) and cand:
                e = cand
                break

    # Extract name / team / opp / kickoff
    pname = first(
        (p or {}).get("name"),
        (p or {}).get("displayName"),
        (p or {}).get("fullName"),
        (p or {}).get("playerName"),
    )
    team = first(
        (p or {}).get("teamAbbreviation"),
        (p or {}).get("team"),
        (p or {}).get("teamCode"),
        (p or {}).get("teamShort"),
    )
    opp = first(
        (e or {}).get("opponentAbbreviation"),
        (e or {}).get("opponent"),
        (e or {}).get("awayTeam"),
        (e or {}).get("homeTeam"),
    )
    k1 = first(
        (e or {}).get("startTimeEt"),
        (e or {}).get("startTime"),
        (e or {}).get("startDate"),
        (e or {}).get("eventStartTime"),
    )
    kickoff_et = iso_or_blank(k1)
    return pname, (team or ""), (opp or ""), kickoff_et


def flatten_one(root, pickable, market, league, fallback_date):
    # derive stat + line from market
    cat = first(
        (market or {}).get("marketCategory"),
        (market or {}).get("category"),
        (market or {}).get("name"),
        "",
    )
    stat = norm_stat(cat)
    threshold = first(
        (market or {}).get("targetValue"),
        (market or {}).get("line"),
        (market or {}).get("target"),
        (market or {}).get("threshold"),
    )
    try:
        threshold = float(threshold)
    except Exception:
        return None

    pname, team, opp, kickoff_et = extract_player_and_event(root, pickable, market)
    if not pname:  # skip if we truly can't find a player name
        return None

    kickoff_et = kickoff_et or fallback_date or ""
    if not stat:
        return None

    return {
        "player_name": str(pname).strip(),
        "team": str(team).strip(),
        "opponent": str(opp).strip(),
        "kickoff_et": kickoff_et,
        "stat_name": stat,
        "threshold": threshold,
        "prop": cat or stat,
        "league": league.lower(),
    }


def collect_pairs(js):
    """
    Return list of (pickable, market) pairs from a wide variety of shapes:
    - { pickable, pickableMarkets: [...] }
    - { pickable, markets: [...] }
    - nested arrays where items have targetValue + category
    - flat market blobs (market only)
    """
    pairs = []

    def walk(x, pickable_ctx=None):
        if isinstance(x, dict):
            p_here = x.get("pickable") or x.get("player") or x.get("pickablePlayer") or pickable_ctx
            if isinstance(x.get("pickableMarkets"), list):
                for m in x["pickableMarkets"]:
                    pairs.append((p_here, m))
            if isinstance(x.get("markets"), list):
                for m in x["markets"]:
                    pairs.append((p_here, m))
            # market-looking dict on its own
            if "targetValue" in x and any(k in x for k in ("marketCategory", "category", "name")):
                pairs.append((p_here, x))
            # continue descending
            for v in x.values():
                walk(v, pickable_ctx=p_here)
        elif isinstance(x, list):
            for v in x:
                walk(v, pickable_ctx=pickable_ctx)

    walk(js, pickable_ctx=None)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument(
        "--league", default="cfb", choices=["cfb", "nfl", "nba", "mlb", "nhl", "custom"]
    )
    ap.add_argument("--date", default="", help="fallback YYYY-MM-DD if kickoff not present")
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--print", type=int, default=0)
    args = ap.parse_args()

    raw = Path(args.in_path).read_text(encoding="utf-8", errors="ignore")
    try:
        js = json.loads(raw)
    except Exception as e:
        print(f"ERROR: not JSON: {e}", file=sys.stderr)
        sys.exit(2)

    pairs = collect_pairs(js)
    if not pairs:
        print("No markets found in capture.", file=sys.stderr)
        sys.exit(3)

    rows, seen = [], set()
    fallback_date = args.date or ""
    for p, m in pairs:
        item = flatten_one(js, p, m, args.league, fallback_date)
        if not item:
            continue
        key = (
            item["player_name"],
            item["team"],
            item["opponent"],
            item["kickoff_et"],
            item["stat_name"],
            item["threshold"],
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append(item)

    if len(rows) < args.min_count:
        print(f"Too few rows after parse: {len(rows)} < {args.min_count}", file=sys.stderr)
        sys.exit(4)

    if args.print > 0:
        for r in rows[: args.print]:
            print(r)
        print(f"... printed {min(args.print, len(rows))} of {len(rows)} rows")
        return

    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_path).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote menu -> {args.out_path} (rows={len(rows)})")


if __name__ == "__main__":
    main()
