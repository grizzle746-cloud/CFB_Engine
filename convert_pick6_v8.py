#!/usr/bin/env python3
# convert_pick6_v8.py — DK Pick6 -> engine menu (team fix + better category)
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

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


def float_or_none(x):
    try:
        return float(x)
    except Exception:
        return None


def detect_market_blob(d):
    """Return (category, line) from a market-like dict, incl. nested options."""
    if not isinstance(d, dict):
        return (None, None)
    cat = first(d.get("marketCategory"), d.get("category"), d.get("name"))
    if not cat and "marketCategoryId" in d:
        cat = f"cat_{d['marketCategoryId']}"
    line = first(
        d.get("targetValue"),
        d.get("line"),
        d.get("target"),
        d.get("threshold"),
        d.get("targetDecimal"),
    )
    line = float_or_none(line)
    if line is None and isinstance(d.get("pickableMarketOptions"), list):
        for opt in d["pickableMarketOptions"]:
            line = first(
                opt.get("targetValue"),
                opt.get("line"),
                opt.get("target"),
                opt.get("threshold"),
                opt.get("targetDecimal"),
            )
            line = float_or_none(line)
            if line is not None:
                break
    if line is None:
        for k, v in d.items():
            kl = str(k).lower()
            if ("target" in kl or kl.endswith("line")) and isinstance(v, (int, float, str)):
                line = float_or_none(v)
                if line is not None:
                    break
    return (cat, line) if (cat and line is not None) else (None, None)


def collect_triples(js):
    """Yield (pickable_ctx, market_dict, container_dict)."""
    triples = []

    def walk(x, pickable_ctx=None, container=None):
        if isinstance(x, dict):
            if "pickable" in x and "pickableMarkets" in x:
                pickable_ctx = x.get("pickable")
                container = x
            elif "pickableEntities" in x or "pickableId" in x:
                pickable_ctx = x
            if isinstance(x.get("pickableMarkets"), list):
                for m in x["pickableMarkets"]:
                    triples.append((pickable_ctx, m, x))
            if isinstance(x.get("markets"), list):
                for m in x["markets"]:
                    triples.append((pickable_ctx, m, x))
            # generic market-ish dict (let detector decide)
            cat, line = detect_market_blob(x)
            if cat and line is not None:
                triples.append((pickable_ctx, x, container or x))
            for v in x.values():
                walk(v, pickable_ctx, container)
        elif isinstance(x, list):
            for v in x:
                walk(v, pickable_ctx, container)

    walk(js, None, None)
    return triples


def resolve_category(mkt, pickable_ctx, container):
    # market-level first
    cat = first(mkt.get("marketCategory"), mkt.get("category"), mkt.get("name"))
    if cat:
        return cat
    # container-level marketCategory object
    if isinstance(container, dict):
        mc = container.get("marketCategory") or {}
        cat = first(mc.get("marketName"), mc.get("marketPillName"), mc.get("marketDescription"))
        if cat:
            return cat
    # last resort: id -> cat_xxx
    if isinstance(pickable_ctx, dict) and "marketCategoryId" in pickable_ctx:
        return f"cat_{pickable_ctx['marketCategoryId']}"
    return None


def first_team_id_in_entity(ent):
    """Search entity subtree for a teamId."""
    found = None

    def walk(x):
        nonlocal found
        if found is not None:
            return
        if isinstance(x, dict):
            if "teamId" in x and isinstance(x["teamId"], (int, float)):
                found = int(x["teamId"])
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(ent)
    return found


def extract_player_event(p_ctx, fallback_date):
    """Prefer entity.teamAbbreviation; else match entity teamId to home/away teamId."""
    pname = team = opp = ""
    kickoff = ""
    if not isinstance(p_ctx, dict):
        return pname, team, opp, (fallback_date or "")
    ents = p_ctx.get("pickableEntities")
    if isinstance(ents, list) and ents:
        ent = ents[0]
        pname = (
            first(
                ent.get("displayName"), ent.get("name"), ent.get("fullName"), ent.get("shortName")
            )
            or ""
        )
        team_abbr = first(
            ent.get("teamAbbreviation"),
            ent.get("teamCode"),
            ent.get("teamShort"),
            (ent.get("team") or {}).get("abbreviation")
            if isinstance(ent.get("team"), dict)
            else None,
        )
        comps = ent.get("pickableCompetitions")
        if isinstance(comps, list) and comps:
            cs = (comps[0].get("competitionSummary") or {}) if isinstance(comps[0], dict) else {}
            home = cs.get("homeTeam") or {}
            away = cs.get("awayTeam") or {}
            h_abbr = home.get("abbreviation")
            a_abbr = away.get("abbreviation")
            h_id = home.get("teamId")
            a_id = away.get("teamId")
            kickoff = iso_or_blank(
                first(
                    cs.get("startTimeEt"),
                    cs.get("startTime"),
                    cs.get("startDate"),
                    cs.get("eventStartTime"),
                )
            )
            if team_abbr:
                team = team_abbr
                if team == h_abbr and a_abbr:
                    opp = a_abbr
                elif team == a_abbr and h_abbr:
                    opp = h_abbr
            if not team:
                fid = first_team_id_in_entity(ent)
                if isinstance(fid, int):
                    if h_id == fid and h_abbr and a_abbr:
                        team, opp = h_abbr, a_abbr
                    elif a_id == fid and h_abbr and a_abbr:
                        team, opp = a_abbr, h_abbr
            # If still blank, do not force a wrong guess; leave team/opponent empty.
    return (
        pname.strip(),
        (team or "").strip(),
        (opp or "").strip(),
        (kickoff or fallback_date or ""),
    )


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

    js = json.loads(Path(args.in_path).read_text(encoding="utf-8", errors="ignore"))
    rows, seen = [], set()

    for p_ctx, mkt, container in collect_triples(js):
        # line and coarse category
        coarse_cat, line = detect_market_blob(mkt)
        if not (coarse_cat and line is not None):
            continue
        # resolve a better category name from container (marketName)
        cat = resolve_category(mkt, p_ctx, container) or coarse_cat
        stat = norm_stat(cat)
        if not stat:
            continue

        pname, team, opp, kickoff = extract_player_event(p_ctx, args.date)
        if not pname:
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
