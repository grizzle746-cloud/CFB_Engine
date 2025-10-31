#!/usr/bin/env python3
# convert_pick6_v5.py — robust DK Pick6 capture -> engine menu (JSON)
# - understands: pickable.pickableEntities[].displayName, competitionSummary.{homeTeam,awayTeam}
# - finds markets even if not under "pickableMarkets" (hunts for target*/line keys)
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


def number_or_none(x):
    try:
        return float(x)
    except Exception:
        return None


def detect_market_blob(d):
    """Return (category, line) if this dict looks like a market."""
    if not isinstance(d, dict):
        return (None, None)
    # category/name
    cat = first(d.get("marketCategory"), d.get("category"), d.get("name"))
    if not cat and "marketCategoryId" in d:
        cat = f"cat_{d.get('marketCategoryId')}"
    # line/target
    line = first(
        d.get("targetValue"),
        d.get("line"),
        d.get("target"),
        d.get("targetDecimal"),
        d.get("threshold"),
    )
    if line is None:
        # heuristic: any numeric value on keys containing 'target' or ending in 'line'
        for k, v in d.items():
            kl = str(k).lower()
            if ("target" in kl or kl.endswith("line")) and isinstance(v, (int, float, str)):
                n = number_or_none(v)
                if n is not None:
                    line = n
                    break
    line = number_or_none(line)
    if cat and line is not None:
        return (cat, line)
    return (None, None)


def entity_team_abbr(ent):
    # common places for team abbrev on entity
    return first(
        (ent or {}).get("teamAbbreviation"),
        (ent or {}).get("team"),
        (ent or {}).get("teamCode"),
        (ent or {}).get("teamShort"),
        (ent or {}).get("team", {}).get("abbreviation")
        if isinstance(ent.get("team"), dict)
        else None,
    )


def extract_from_pickable(pickable):
    """Return (player_name, team_abbr, opp_abbr, kickoff_iso) from a pickable dict."""
    pname = team = opp = None
    kickoff = ""
    if not isinstance(pickable, dict):
        return ("", "", "", "")
    ents = pickable.get("pickableEntities")
    ent = ents[0] if isinstance(ents, list) and ents else None
    if ent:
        pname = first(
            ent.get("displayName"), ent.get("name"), ent.get("fullName"), ent.get("shortName")
        )
        team = entity_team_abbr(ent)
        # competition summary carries teams/time
        comps = ent.get("pickableCompetitions")
        if isinstance(comps, list) and comps:
            cs = (comps[0].get("competitionSummary") or {}) if isinstance(comps[0], dict) else {}
            home = (cs.get("homeTeam") or {}).get("abbreviation")
            away = (cs.get("awayTeam") or {}).get("abbreviation")
            # try to deduce opponent from player's team
            if team and home and away:
                if team == home:
                    opp = away
                elif team == away:
                    opp = home
            kickoff = first(
                cs.get("startTimeEt"),
                cs.get("startTime"),
                cs.get("startDate"),
                cs.get("eventStartTime"),
            )
            kickoff = iso_or_blank(kickoff)
    # fallback: sometimes pickable has a flat player
    player = pickable.get("player") if isinstance(pickable.get("player"), dict) else {}
    pname = first(pname, player.get("displayName"), player.get("name"))
    team = first(team, entity_team_abbr(player))
    return (
        str(pname or "").strip(),
        str(team or "").strip(),
        str(opp or "").strip(),
        kickoff or "",
    )


def extract_player_hint_from_market(m):
    return first(
        (m or {}).get("participantName"),
        (m or {}).get("playerName"),
        (m or {}).get("athleteName"),
        (m or {}).get("displayName"),
        (m or {}).get("name"),
    )


def collect_pairs(js):
    """Walk the tree and collect (pickable_ctx, market_dict) pairs."""
    pairs = []

    def walk(x, pickable_ctx=None):
        if isinstance(x, dict):
            # update pickable context if this node looks like a pickable
            if "pickableEntities" in x or "pickableId" in x:
                pickable_ctx = x
            # explicit arrays of markets
            if isinstance(x.get("pickableMarkets"), list):
                for m in x["pickableMarkets"]:
                    pairs.append((pickable_ctx, m))
            if isinstance(x.get("markets"), list):
                for m in x["markets"]:
                    pairs.append((pickable_ctx, m))
            # ad-hoc market blobs anywhere
            cat, line = detect_market_blob(x)
            if cat and line is not None:
                pairs.append((pickable_ctx, dict(x)))  # shallow copy
            # descend
            for v in x.values():
                walk(v, pickable_ctx)
        elif isinstance(x, list):
            for v in x:
                walk(v, pickable_ctx)

    walk(js, None)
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
    rows, seen = [], set()
    for p_ctx, m in pairs:
        cat, line = detect_market_blob(m)
        if not (cat and line is not None):
            continue
        stat = norm_stat(cat)
        if not stat:
            continue
        pname, team, opp, kickoff = extract_from_pickable(p_ctx or {})
        if not pname:
            pname = extract_player_hint_from_market(m) or ""
        if not pname:  # must have at least a name
            continue
        kickoff = kickoff or (args.date or "")
        item = {
            "player_name": pname,
            "team": team,
            "opponent": opp,
            "kickoff_et": kickoff,
            "stat_name": stat,
            "threshold": line,
            "prop": cat,
            "league": args.league.lower(),
        }
        key = (item["player_name"], item["stat_name"], item["threshold"], item["kickoff_et"])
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
