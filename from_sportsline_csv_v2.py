#!/usr/bin/env python3
# from_sportsline_csv_v2.py
# Convert a SportsLine CSV (wide or long) to the engine's canonical long format:
# columns -> player_name,pos,team,opponent,game_date,kickoff_et,stat_name,projection,source
import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

STAT_MAP = {
    "passing yards": "pass_yds",
    "pass yards": "pass_yds",
    "pass_yards": "pass_yds",
    "rushing yards": "rush_yds",
    "rush yards": "rush_yds",
    "rush_yards": "rush_yds",
    "receiving yards": "rec_yds",
    "rec yards": "rec_yds",
    "receiving_yards": "rec_yds",
    "receptions": "rec",
    "catches": "rec",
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


# normalize header -> lookup key
def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).strip().lower()).strip()


# try to coerce to float
def fnum(v):
    try:
        if v in (None, "", "-", "N/A"):
            return None
        return float(str(v).replace(",", ""))
    except Exception:
        return None


# best-effort ISO date (YYYY-MM-DD) from string
def iso_date(s, fallback=""):
    if not s:
        return fallback
    t = str(s).strip()
    # try yyyy-mm-dd first
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    # try mm/dd/yyyy
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", t)
    if m:
        return f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
    # try to parse any datetime-ish and take date
    try:
        return datetime.fromisoformat(t.replace("Z", "+00:00")).date().isoformat()
    except Exception:
        pass
    # pull date from "YYYY-MM-DD HH:MM" etc.
    m = re.search(r"(\d{4}-\d{2}-\d{2})", t)
    if m:
        return m.group(1)
    return fallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--league", default="cfb")
    ap.add_argument("--date", default="", help="fallback YYYY-MM-DD")
    ap.add_argument("--source", default="Sportsline")
    args = ap.parse_args()

    p = Path(args.in_path)
    rows = list(csv.DictReader(p.open("r", encoding="utf-8", errors="ignore")))
    if not rows:
        Path(args.out_path).write_text("", encoding="utf-8")
        return

    # build header map
    headers = {norm(k): k for k in rows[0].keys()}

    def pick(*cands):
        for c in cands:
            if c in headers:
                return headers[c]
        return None

    col_player = pick("player", "name", "player name")
    col_pos = pick("pos", "position")
    col_team = pick("team", "tm", "team code", "team abbrev", "team abbreviation")
    col_opp = pick("opponent", "opp", "opp team", "opponent team", "oppteam")
    col_gdate = pick("game_date", "game date", "date", "match date", "event date")
    col_kick = pick("kickoff_et", "kickoff", "kickoff (et)", "start time et", "start", "time et")

    # detect if file is already long (stat_name/projection present)
    col_stat = pick("stat_name", "stat", "market", "prop")
    col_proj = pick("projection", "proj", "value", "mean", "avg")

    # candidate stat headers for wide format
    stat_headers = []
    if col_stat is None or col_proj is None:
        for hk in rows[0].keys():
            nk = norm(hk)
            # map via known keys
            sm = STAT_MAP.get(nk)
            if not sm:
                # fuzzy: remove spaces/underscores and try again
                nk2 = nk.replace(" ", "_")
                sm = STAT_MAP.get(nk2)
            if not sm:
                # more fuzzy for common labels
                if nk in ("passing", "passing yd", "passing yds"):
                    sm = "pass_yds"
                elif nk in ("rushing", "rushing yd", "rushing yds"):
                    sm = "rush_yds"
                elif nk in ("receiving", "receiving yd", "receiving yds"):
                    sm = "rec_yds"
                elif nk in ("reception", "receptions"):
                    sm = "rec"
            if sm:
                stat_headers.append((hk, sm))

    out = []
    for r in rows:
        player = (r.get(col_player, "") or "").strip()
        if not player:
            continue
        pos = (r.get(col_pos, "") or "").strip()
        team = (r.get(col_team, "") or "").strip()
        opp = (r.get(col_opp, "") or "").strip()
        gdate = iso_date(r.get(col_gdate, ""), args.date)
        kick = (r.get(col_kick, "") or "").strip()

        if col_stat and col_proj:
            # long format
            sname_raw = (r.get(col_stat, "") or "").strip()
            sname = STAT_MAP.get(norm(sname_raw), sname_raw.replace(" ", "_").lower())
            proj = fnum(r.get(col_proj))
            if proj is not None and sname:
                out.append(
                    {
                        "player_name": player,
                        "pos": pos,
                        "team": team,
                        "opponent": opp,
                        "game_date": gdate,
                        "kickoff_et": kick,
                        "stat_name": sname,
                        "projection": proj,
                        "source": args.source,
                    }
                )
        else:
            # wide format: iterate stat columns we recognized
            for hk, key in stat_headers:
                proj = fnum(r.get(hk))
                if proj is None:
                    continue
                out.append(
                    {
                        "player_name": player,
                        "pos": pos,
                        "team": team,
                        "opponent": opp,
                        "game_date": gdate,
                        "kickoff_et": kick,
                        "stat_name": key,
                        "projection": proj,
                        "source": args.source,
                    }
                )

    # write out
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out_path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "player_name",
                "pos",
                "team",
                "opponent",
                "game_date",
                "kickoff_et",
                "stat_name",
                "projection",
                "source",
            ],
        )
        w.writeheader()
        for r in out:
            w.writerow(r)
    print(f"Wrote projections -> {args.out_path} (rows={len(out)})")


if __name__ == "__main__":
    main()
