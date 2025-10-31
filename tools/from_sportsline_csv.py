#!/usr/bin/env python
import argparse
import re
from pathlib import Path

import pandas as pd

# Canonical stat names used by your engine
CANON = {
    "Receiving Yards": ["Receiving Yards", "Rec Yds", "RECYDS", "REC_YDS", "REC YDS", "REC_Yards"],
    "Rushing Yards": ["Rushing Yards", "Rush Yds", "RUSHYDS", "RUSH_YDS", "RUSH YDS", "RUSH_Yards"],
    "Passing Yards": ["Passing Yards", "Pass Yds", "PASSYDS", "PASS_YDS", "PASS YDS", "PASS_Yards"],
    "Receptions": ["Receptions", "REC", "Recs"],
    "Completions": ["Completions", "Comp", "COMP"],
    "Passing Attempts": ["Passing Attempts", "Pass Att", "ATT", "PassAtt", "Pass ATT"],
    "Rushing Attempts": ["Rushing Attempts", "Rush Att", "RUSH ATT", "RushAtt", "Rush ATT"],
    "Passing TDs": ["Passing TDs", "Pass TD", "PASS TD", "PassTD", "Passing TD"],
    "Rushing TDs": ["Rushing TDs", "Rush TD", "RUSH TD", "RushTD", "Rushing TD"],
    "Receiving TDs": ["Receiving TDs", "Rec TD", "REC TD", "RecTD", "Receiving TD"],
}

# Likely column names for identity fields in Sportsline exports
COL_ALIASES = {
    "player_name": ["player_name", "Player", "PLAYER", "Name", "Athlete"],
    "pos": ["pos", "Pos", "POS", "Position"],
    "team": ["team", "Team", "TEAM"],
    "opponent": [
        "opponent",
        "Opp",
        "Opponent",
        "OPP",
        "OppTeam",
        "Opp Team",
        "Opponent Team",
        "Opp Team Abbr",
    ],
    "game_date": ["game_date", "Date", "GAME_DATE", "Game Date", "GameDate"],
    "kickoff_et": ["kickoff_et", "Time", "Kickoff", "Kickoff ET", "KickoffET"],
}


def find_col(df, names):
    """Return the first matching column in df for any of the provided names (case-insensitive)."""
    lower_to_real = {c.lower(): c for c in df.columns}
    for n in names:
        # exact
        if n in df.columns:
            return n
        # case-insensitive
        c = lower_to_real.get(n.lower())
        if c:
            return c
    return None


def canonicalize_stats(df):
    """
    Map the CSV's stat columns to canonical engine stat names.
    First try alias lists, then fall back to a fuzzy match.
    """
    mapping = {}
    lower_to_real = {c.lower(): c for c in df.columns}

    # Try the explicit alias lists
    for canon, variants in CANON.items():
        for v in variants:
            col = lower_to_real.get(v.lower())
            if col:
                mapping[col] = canon
                break

    # Fuzzy pass: look at stripped/letters-only versions
    def kstrip(s: str) -> str:
        return re.sub(r"[^a-z]", "", s.lower())

    for c in df.columns:
        if c in mapping:
            continue
        key = kstrip(c)
        # receiving yards
        if ("rec" in key and "yd" in key) and "Receiving Yards" not in mapping.values():
            mapping[c] = "Receiving Yards"
            continue
        # rushing yards
        if ("rush" in key and "yd" in key) and "Rushing Yards" not in mapping.values():
            mapping[c] = "Rushing Yards"
            continue
        # passing yards
        if ("pass" in key and "yd" in key) and "Passing Yards" not in mapping.values():
            mapping[c] = "Passing Yards"
            continue
        # receptions
        if key in ("rec", "receptions") and "Receptions" not in mapping.values():
            mapping[c] = "Receptions"
            continue
        # completions
        if ("comp" in key) and "Completions" not in mapping.values():
            mapping[c] = "Completions"
            continue
        # attempts
        if ("pass" in key and "att" in key) and "Passing Attempts" not in mapping.values():
            mapping[c] = "Passing Attempts"
            continue
        if ("rush" in key and "att" in key) and "Rushing Attempts" not in mapping.values():
            mapping[c] = "Rushing Attempts"
            continue
        # TDs
        if (
            "pass" in key and ("td" in key or "touchdown" in key)
        ) and "Passing TDs" not in mapping.values():
            mapping[c] = "Passing TDs"
            continue
        if (
            "rush" in key and ("td" in key or "touchdown" in key)
        ) and "Rushing TDs" not in mapping.values():
            mapping[c] = "Rushing TDs"
            continue
        if (
            "rec" in key and ("td" in key or "touchdown" in key)
        ) and "Receiving TDs" not in mapping.values():
            mapping[c] = "Receiving TDs"
            continue

    return mapping


def main():
    ap = argparse.ArgumentParser(description="Normalize Sportsline CSV -> engine long format")
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--league", choices=["nfl", "cfb"], required=True)
    ap.add_argument("--date", required=False, help="YYYY-MM-DD override if CSV missing date")
    ap.add_argument("--source", default="Sportsline")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    p = Path(args.in_path)
    if not p.exists():
        raise SystemExit(f"CSV not found: {p}")

    df = pd.read_csv(p, encoding="utf-8-sig")
    if args.verbose:
        print(f"[converter] read {len(df)} rows from {p.name}")
        print(f"[converter] columns: {list(df.columns)}")

    # Identify key columns
    cols = {k: find_col(df, v) for k, v in COL_ALIASES.items()}
    for k in ["player_name", "pos", "team", "opponent"]:
        if not cols[k]:
            raise SystemExit(f"Missing column for '{k}'. Found columns: {list(df.columns)}")

    # Map stat columns
    stat_map = canonicalize_stats(df)
    stat_cols = [c for c in stat_map.keys() if c not in cols.values()]
    if not stat_cols:
        print("[converter] WARNING: No stat columns detected. Check header names in your CSV.")
    if args.verbose:
        print(f"[converter] mapped stats: {[(c, stat_map[c]) for c in stat_cols]}")

    # Build core identity frame
    core = df[[cols["player_name"], cols["pos"], cols["team"], cols["opponent"]]].copy()
    core.columns = ["player_name", "pos", "team", "opponent"]

    # Game date & kickoff
    if args.date:
        core["game_date"] = args.date
    else:
        gdcol = cols["game_date"]
        core["game_date"] = df[gdcol] if gdcol else ""
    core["kickoff_et"] = df[cols["kickoff_et"]] if cols["kickoff_et"] else ""

    core["source"] = args.source

    # Long melt by stat columns
    parts = []
    for c in stat_cols:
        part = core.copy()
        part["stat_name"] = stat_map[c]
        part["projection"] = pd.to_numeric(df[c], errors="coerce")
        parts.append(part)

    if parts:
        out = pd.concat(parts, ignore_index=True)
    else:
        # no stat cols -> still write an empty skeleton CSV so engine won't crash
        out = core.copy()
        out["stat_name"] = ""
        out["projection"] = pd.NA
        out = out.head(0)

    # Light cleanup
    for s in [
        "player_name",
        "pos",
        "team",
        "opponent",
        "game_date",
        "kickoff_et",
        "stat_name",
        "source",
    ]:
        out[s] = out[s].astype(str).str.strip()

    out = out.dropna(subset=["projection"])
    out.to_csv(args.out_path, index=False)
    if args.verbose:
        print(f"[converter] wrote {len(out)} rows -> {args.out_path}")


if __name__ == "__main__":
    main()
