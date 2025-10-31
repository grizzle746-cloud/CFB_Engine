#!/usr/bin/env python3
# from_sportsline_csv_v3_auto.py
# Converts a SportsLine CSV (wide or long; any common delimiter) into canonical long format:
#   player_name,pos,team,opponent,game_date,kickoff_et,stat_name,projection,source

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

STAT_MAP = {
    "passing yards": "pass_yds",
    "pass yards": "pass_yds",
    "pass_yards": "pass_yds",
    "passyds": "pass_yds",
    "pass yds": "pass_yds",
    "rushing yards": "rush_yds",
    "rush yards": "rush_yds",
    "rush_yards": "rush_yds",
    "rushyds": "rush_yds",
    "rush yds": "rush_yds",
    "receiving yards": "rec_yds",
    "rec yards": "rec_yds",
    "receiving_yards": "rec_yds",
    "recyds": "rec_yds",
    "rec yds": "rec_yds",
    "receptions": "rec",
    "reception": "rec",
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

ID_SYNONYMS = {
    "player": {"player", "player name", "name"},
    "pos": {"pos", "position"},
    "team": {"team", "tm", "team code", "team abbrev", "team abbreviation"},
    "opponent": {"opponent", "opp", "opp team", "opponent team", "oppteam"},
    "game_date": {"game_date", "game date", "date", "match date", "event date"},
    "kickoff_et": {
        "kickoff_et",
        "kickoff",
        "kickoff (et)",
        "start time et",
        "start",
        "time et",
        "kickoff time",
    },
    "stat_name": {"stat_name", "stat", "market", "prop"},
    "projection": {"projection", "proj", "value", "mean", "avg", "average"},
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").strip().lower()).strip()


def iso_date(s, fallback=""):
    if not s:
        return fallback
    t = str(s).strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", t)
    if m:
        return f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
    try:
        return datetime.fromisoformat(t.replace("Z", "+00:00")).date().isoformat()
    except Exception:
        pass
    m = re.search(r"(\d{4}-\d{2}-\d{2})", t)
    if m:
        return m.group(1)
    return fallback


def fnum(v):
    try:
        if v in (None, "", "-", "—", "N/A", "NA"):
            return None
        return float(str(v).replace(",", ""))
    except Exception:
        return None


def pick(headers_norm, *aliases):
    want = set(a for a in aliases for a in a)  # flatten sets
    for key_norm, orig in headers_norm.items():
        if key_norm in want:
            return orig
    return None


def guess_stat_key(header_label_norm: str) -> str:
    # direct map
    if header_label_norm in STAT_MAP:
        return STAT_MAP[header_label_norm]
    # compacted versions
    compact = header_label_norm.replace(" ", "_")
    if compact in STAT_MAP:
        return STAT_MAP[compact]
    # common variants
    if header_label_norm in {"passing", "passing yd", "passing yds"}:
        return "pass_yds"
    if header_label_norm in {"rushing", "rushing yd", "rushing yds"}:
        return "rush_yds"
    if header_label_norm in {"receiving", "receiving yd", "receiving yds"}:
        return "rec_yds"
    return header_label_norm.replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--league", default="cfb")
    ap.add_argument("--date", default="", help="fallback YYYY-MM-DD")
    ap.add_argument("--source", default="Sportsline")
    args = ap.parse_args()

    raw = Path(args.in_path).read_text(encoding="utf-8-sig", errors="ignore")
    # sniff delimiter
    try:
        dialect = csv.Sniffer().sniff(raw.splitlines()[0] if raw else ",")
        delim = dialect.delimiter
    except Exception:
        delim = ","

    rdr = csv.DictReader(raw.splitlines(), delimiter=delim)
    rows = list(rdr)
    if not rows:
        Path(args.out_path).write_text("", encoding="utf-8")
        print(f"Wrote projections -> {args.out_path} (rows=0)")
        return

    headers_norm = {norm(k): k for k in rows[0].keys()}

    # identify id columns
    col_player = pick(headers_norm, ID_SYNONYMS["player"]) or next(
        (k for k in rows[0] if "player" in norm(k)), None
    )
    col_pos = pick(headers_norm, ID_SYNONYMS["pos"])
    col_team = pick(headers_norm, ID_SYNONYMS["team"])
    col_opp = pick(headers_norm, ID_SYNONYMS["opponent"])
    col_gdate = pick(headers_norm, ID_SYNONYMS["game_date"])
    col_kick = pick(headers_norm, ID_SYNONYMS["kickoff_et"])

    col_stat = pick(headers_norm, ID_SYNONYMS["stat_name"])
    col_proj = pick(headers_norm, ID_SYNONYMS["projection"])

    out = []

    if col_stat and col_proj:
        # LONG format path
        for r in rows:
            player = (r.get(col_player, "") or "").strip()
            if not player:
                continue
            sname_raw = (r.get(col_stat, "") or "").strip()
            proj = fnum(r.get(col_proj))
            if proj is None:
                continue
            sname = STAT_MAP.get(norm(sname_raw), guess_stat_key(norm(sname_raw)))
            out.append(
                {
                    "player_name": player,
                    "pos": (r.get(col_pos, "") or "").strip(),
                    "team": (r.get(col_team, "") or "").strip(),
                    "opponent": (r.get(col_opp, "") or "").strip(),
                    "game_date": iso_date(r.get(col_gdate, ""), args.date),
                    "kickoff_et": (r.get(col_kick, "") or "").strip(),
                    "stat_name": sname,
                    "projection": proj,
                    "source": args.source,
                }
            )
    else:
        # WIDE format path: any numeric column that is NOT an id/metadata becomes a stat
        id_like = {x for x in [col_player, col_pos, col_team, col_opp, col_gdate, col_kick] if x}
        # also exclude columns that look like meta
        for k in list(headers_norm.values()):
            nk = norm(k)
            if nk in {"book", "source", "sportsbook", "note", "notes", "id", "gid", "pid"}:
                id_like.add(k)
        # choose stat columns by numeric content
        stat_cols = []
        for k in rows[0].keys():
            if k in id_like:
                continue
            # if at least one row is numeric, treat as stat
            if any(fnum(r.get(k)) is not None for r in rows[:50]):
                stat_cols.append(k)

        for r in rows:
            player = (r.get(col_player, "") or "").strip()
            if not player:
                continue
            for sk in stat_cols:
                val = fnum(r.get(sk))
                if val is None:
                    continue
                sname = guess_stat_key(norm(sk))
                out.append(
                    {
                        "player_name": player,
                        "pos": (r.get(col_pos, "") or "").strip(),
                        "team": (r.get(col_team, "") or "").strip(),
                        "opponent": (r.get(col_opp, "") or "").strip(),
                        "game_date": iso_date(r.get(col_gdate, ""), args.date),
                        "kickoff_et": (r.get(col_kick, "") or "").strip(),
                        "stat_name": sname,
                        "projection": val,
                        "source": args.source,
                    }
                )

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
