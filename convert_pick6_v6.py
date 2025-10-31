#!/usr/bin/env python3
# convert_pick6_v6.py — DK Pick6 capture -> engine menu (JSON)
# Handles: { pickable, pickableMarkets[], marketCategory{marketName}, pickableEntities[].pickableCompetitions[].competitionSummary }
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

# -------- helpers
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


def norm_stat(cat):
    if not cat:
        return ""
    c = str(cat).strip().lower()
    return STAT_MAP.get(c, re.sub(r"[^a-z0-9_]+", "_", c).strip("_"))


def first_team_id_in_entity(ent):
    found = None

    def walk(x):
        nonlocal found
        if found is not None:
            return
        if isinstance(x, dict):
            if "teamId" in x:
                found = x["teamId"]
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(ent)
    return found


# -------- tree walkers
def collect_pairs_with_container(js):
    """
    Return (pickable_ctx, market_dict, container_dict) triples.
    container_dict usually has marketCategory.marketName.
    """
    pairs = []

    def walk(x, pickable_ctx=None, container=None):
        if isinstance(x, dict):
            # container level that holds both a pickable and its markets
            if "pickable" in x and "pickableMarkets" in x:
                pickable_ctx = x.get("pickable")
                container = x
            elif "pickableEntities" in x or "pickableId" in x:
                pickable_ctx = x  # pickable-like blob
            # arrays of markets
            if isinstance(x.get("pickableMarkets"), list):
                for m in x["pickableMarkets"]:
                    pairs.append((pickable_ctx, m, x))
            if isinstance(x.get("markets"), list):
                for m in x["markets"]:
                    pairs.append((pickable_ctx, m, x))
            # flat market-ish blobs
            if "targetValue" in x and any(
                k in x for k in ("marketCategory", "category", "name", "marketCategoryId")
            ):
                pairs.append((pickable_ctx, x, container or x))
            # descend
            for v in x.values():
                walk(v, pickable_ctx, container)
        elif isinstance(x, list):
            for v in x:
                walk(v, pickable_ctx, container)

    walk(js, None, None)
    return pairs


def resolve_category(market, pickable_ctx, container):
    # 1) on the market itself
    cat = first(market.get("marketCategory"), market.get("category"), market.get("name"))
    if cat:
        return cat
    # 2) on the container (very common)
    if isinstance(container, dict):
        mc = container.get("marketCategory") or {}
        cat = first(mc.get("marketName"), mc.get("marketPillName"), mc.get("marketDescription"))
        if cat:
            return cat
    # 3) fallback to pickable_ctx id (rare)
    if isinstance(pickable_ctx, dict) and "marketCategoryId" in pickable_ctx:
        return f"cat_{pickable_ctx['marketCategoryId']}"
    return None


def extract_player_event(pickable_ctx, fallback_date):
    pname = team = opp = ""
    kickoff = ""
    if not isinstance(pickable_ctx, dict):
        return pname, team, opp, (fallback_date or "")
    ents = pickable_ctx.get("pickableEntities")
    if isinstance(ents, list) and ents:
        ent = ents[0]
        pname = (
            first(
                ent.get("displayName"), ent.get("name"), ent.get("fullName"), ent.get("shortName")
            )
            or ""
        )
        comps = ent.get("pickableCompetitions")
        if isinstance(comps, list) and comps:
            cs = (comps[0].get("competitionSummary") or {}) if isinstance(comps[0], dict) else {}
            home = cs.get("homeTeam") or {}
            away = cs.get("awayTeam") or {}
            kickoff = (
                first(
                    cs.get("startTimeEt"),
                    cs.get("startTime"),
                    cs.get("startDate"),
                    cs.get("eventStartTime"),
                )
                or ""
            )
            kickoff = iso_or_blank(kickoff) or (fallback_date or "")
            # infer player's team via first teamId occurrence within entity subtree
            fid = first_team_id_in_entity(ent)
            if fid == home.get("teamId"):
                team, opp = home.get("abbreviation", ""), away.get("abbreviation", "")
            elif fid == away.get("teamId"):
                team, opp = away.get("abbreviation", ""), home.get("abbreviation", "")
    return (
        pname.strip(),
        (team or "").strip(),
        (opp or "").strip(),
        (kickoff or fallback_date or ""),
    )


# -------- main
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

    rows, seen = [], set()
    for p_ctx, mkt, container in collect_pairs_with_container(js):
        # line
        line = first(
            mkt.get("targetValue"), mkt.get("line"), mkt.get("target"), mkt.get("threshold")
        )
        try:
            line = float(line)
        except Exception:
            continue
        # category -> stat
        cat = resolve_category(mkt, p_ctx, container)
        stat = norm_stat(cat or "")
        if not stat:
            continue
        # player/event
        pname, team, opp, kickoff = extract_player_event(p_ctx, args.date)
        if not pname:
            # last-ditch from market blob
            pname = first(
                mkt.get("participantName"),
                mkt.get("playerName"),
                mkt.get("athleteName"),
                mkt.get("displayName"),
                mkt.get("name"),
            )
        if not pname:
            continue

        item = {
            "player_name": pname,
            "team": team,
            "opponent": opp,
            "kickoff_et": kickoff or (args.date or ""),
            "stat_name": stat,
            "threshold": line,
            "prop": cat or stat,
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
