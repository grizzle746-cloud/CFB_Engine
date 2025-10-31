#!/usr/bin/env python3
# convert_pick6_v2.py — DK Pick6 capture -> engine menu (JSON)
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


# map DK market category names -> engine stat keys (extend as needed)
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


def flatten_one(pickable, market, league, fallback_date):
    pe = pickable or {}
    player = first(
        pe.get("player"), pe.get("pickablePlayer"), pe.get("pickable", {}).get("player"), {}
    )
    event = first(pe.get("event"), pe.get("game"), pe.get("pickableEvent"), {})
    pname = first(player.get("name"), player.get("displayName"), player.get("fullName"), "")
    team = first(player.get("teamAbbreviation"), player.get("team"), player.get("teamCode"), "")
    opp = first(
        event.get("opponentAbbreviation"),
        event.get("opponent"),
        event.get("awayTeam"),
        event.get("homeTeam"),
        "",
    )
    k1 = first(
        event.get("startTimeEt"),
        event.get("startTime"),
        event.get("startDate"),
        event.get("eventStartTime"),
    )
    kickoff_et = iso_or_blank(k1) or fallback_date

    cat = first(market.get("marketCategory"), market.get("category"), market.get("name"), "")
    stat = norm_stat(cat)
    threshold = first(
        market.get("targetValue"), market.get("line"), market.get("target"), market.get("threshold")
    )
    try:
        threshold = float(threshold)
    except Exception:
        return None

    if not (pname and stat and threshold is not None):
        return None

    return {
        "player_name": pname,
        "team": (team or "").strip(),
        "opponent": (opp or "").strip(),
        "kickoff_et": kickoff_et,
        "stat_name": stat,
        "threshold": threshold,
        "prop": cat or stat,
        "league": league.lower(),
    }


def collect_pairs(js):
    pairs = []

    def walk(x):
        if isinstance(x, dict):
            if "pickable" in x and isinstance(x.get("pickableMarkets"), list):
                p = x.get("pickable")
                for m in x["pickableMarkets"]:
                    pairs.append((p, m))
            if isinstance(x.get("markets"), list):
                p = x.get("pickable") or x.get("player") or x.get("pickablePlayer")
                for m in x["markets"]:
                    pairs.append((p, m))
            if "targetValue" in x and any(k in x for k in ("marketCategory", "category", "name")):
                pairs.append((None, x))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(js)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument(
        "--league", default="cfb", choices=["cfb", "nfl", "nba", "mlb", "nhl", "custom"]
    )
    ap.add_argument("--date", default="", help="fallback YYYY-MM-DD")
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
        item = flatten_one(p, m, args.league, fallback_date)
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
