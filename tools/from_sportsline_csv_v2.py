#!/usr/bin/env python3
"""
Sportsline CSV -> Engine Long Format Converter

Usage (PowerShell/Windows):
  (.venv) PS C:\\CFB_Engine> python sportsline-converter.py \
      --in data\\sportsline.csv \
      --out data\\engine_long.csv \
      --league cfb \
      --date 2025-10-03 \
      --verbose

What it does
- Detects player identity columns via common aliases
- Canonicalizes stat columns (Passing/Rushing/Receiving Yards)
- Derives opponent from GAME/Matchup (e.g., "NE @ DAL", "DAL vs NE", "DAL-NE") when not present
- Produces a long-format CSV with columns:
    player_name,pos,team,opponent,game,game_date,kickoff_et,stat_name,projection,league,source
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

# ----------------------------
# Config: aliases & canon map
# ----------------------------

# Canonical stat names expected by the engine and common variants
CANON: dict[str, Iterable[str]] = {
    "Passing Yards": [
        "PASSYD",
        "PASS_YD",
        "PASS YD",
        "PASS YDS",
        "PASSINGYARDS",
        "PASSING YARDS",
        "PASS YARDS",
        "PYDS",
        "PYD",
    ],
    "Rushing Yards": [
        "RUSHYD",
        "RUSH_YD",
        "RUSH YD",
        "RUSH YDS",
        "RUSHINGYARDS",
        "RUSHING YARDS",
        "RUSH YARDS",
        "RYDS",
        "RYD",
    ],
    "Receiving Yards": [
        "RECYD",
        "REC_YD",
        "REC YD",
        "REC YDS",
        "RECEIVINGYARDS",
        "RECEIVING YARDS",
        "REC YARDS",
        "RECYDS",
        "RECYD",
    ],
}

# Identity column aliases we’ll try to find (case-insensitive)
COL_ALIASES: dict[str, Iterable[str]] = {
    "player_name": ["PLAYER", "Player", "player", "Athlete", "Name", "PLAYER NAME", "PLAYER_NAME"],
    "pos": ["POS", "Pos", "Position", "position"],
    "team": ["TEAM", "Team", "team", "TeamAbbr", "TEAM_ABBR"],
    # opponent may be missing; we’ll derive from GAME if needed
    "opponent": ["OPP", "Opp", "opponent", "Opponent", "OppTeam"],
    "game": ["GAME", "Game", "Matchup", "MATCHUP"],  # e.g., "NE @ DAL" or "DAL-NE"
    "game_date": ["Date", "GAME_DATE", "Game Date", "game_date", "DATE"],
    "kickoff_et": ["Time", "Kickoff", "kickoff_et", "Kickoff ET", "KICKOFF_ET"],
}

# ----------------------------
# Helpers
# ----------------------------


def find_col(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    """Return the first matching column in *df* for any of the *names* (case-insensitive)."""
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n in df.columns:
            return n
        real = lower.get(n.lower())
        if real:
            return real
    return None


def parse_matchup(game_str: object) -> tuple[str | None, str | None]:
    """
    Return (away, home) team abbreviations if we can, else (None, None).
    Handles forms like:
      "NE @ DAL", "DAL vs NE", "DAL-NE", "DAL v NE", "DAL at NE"
    Also tolerates extra whitespace and em-dashes.
    """
    if not isinstance(game_str, str):
        return (None, None)

    s = re.sub(r"\s+", " ", game_str.strip().upper())
    # Normalize common separators
    s = (
        s.replace("VS.", "VS")
        .replace(" V ", " VS ")
        .replace(" AT ", " @ ")
        .replace("—", " - ")
        .replace("-", " - ")
    )

    # A @ B  → away@home
    m = re.search(r"\b([A-Z]{2,4})\s*@\s*([A-Z]{2,4})\b", s)
    if m:
        return (m.group(1), m.group(2))

    # A VS B → neutral-ish; assume A is away, B is home
    m = re.search(r"\b([A-Z]{2,4})\s*VS\s*([A-Z]{2,4})\b", s)
    if m:
        return (m.group(1), m.group(2))

    # A - B  → unknown which is home; assume A away, B home
    m = re.search(r"\b([A-Z]{2,4})\s*-\s*([A-Z]{2,4})\b", s)
    if m:
        return (m.group(1), m.group(2))

    return (None, None)


def derive_opponent(row_team: object, row_game: object) -> str | None:
    away, home = parse_matchup(row_game)
    if not away or not home or not isinstance(row_team, str):
        return None
    team = row_team.strip().upper()
    if team == away:
        return home
    if team == home:
        return away
    # If team codes don’t match the matchup abbreviations, give up
    return None


def canonicalize_stats(df: pd.DataFrame) -> dict[str, str]:
    """Map detected stat *columns* in df to canonical names. Returns {column_name: canonical_stat}."""
    mapping: dict[str, str] = {}
    lower = {c.lower(): c for c in df.columns}

    # Exact/alias matches first
    for canon, variants in CANON.items():
        for v in variants:
            c = lower.get(v.lower())
            if c:
                mapping[c] = canon
                break

    # Fallback: fuzzy by letters only
    def key(s: str) -> str:
        return re.sub(r"[^a-z]", "", s.lower())

    have = set(mapping.values())
    for c in df.columns:
        if c in mapping:
            continue
        k = key(c)
        if "pass" in k and "yd" in k and "Passing Yards" not in have:
            mapping[c] = "Passing Yards"
            have.add("Passing Yards")
            continue
        if "rush" in k and "yd" in k and "Rushing Yards" not in have:
            mapping[c] = "Rushing Yards"
            have.add("Rushing Yards")
            continue
        if ("rec" in k or "receiv" in k) and "yd" in k and "Receiving Yards" not in have:
            mapping[c] = "Receiving Yards"
            have.add("Receiving Yards")
            continue

    return mapping


# ----------------------------
# Main
# ----------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Normalize Sportsline CSV -> engine long format")
    ap.add_argument("--in", dest="in_path", required=True, help="Input Sportsline CSV path")
    ap.add_argument("--out", dest="out_path", required=True, help="Output normalized CSV path")
    ap.add_argument(
        "--league", choices=["nfl", "cfb"], required=True, help="League for output rows"
    )
    ap.add_argument("--date", required=False, help="YYYY-MM-DD fallback if CSV missing date")
    ap.add_argument(
        "--source", default="Sportsline", help="Source label to write in 'source' column"
    )
    ap.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = ap.parse_args()

    p = Path(args.in_path)
    if not p.exists():
        raise SystemExit(f"CSV not found: {p}")

    # Read CSV
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(p, encoding_errors="ignore")

    if args.verbose:
        print(f"[converter] read {len(df)} rows from {p.name}")
        print(f"[converter] columns: {list(df.columns)}")

    # Find identity columns
    cols: dict[str, str | None] = {k: find_col(df, v) for k, v in COL_ALIASES.items()}
    missing_core = [k for k in ("player_name", "pos", "team") if not cols[k]]
    if missing_core:
        raise SystemExit(f"Missing required column(s): {missing_core}. Found: {list(df.columns)}")

    # Map stat columns
    stat_map = canonicalize_stats(df)
    stat_cols = [c for c in stat_map.keys() if c not in (cols.values())]
    if not stat_cols:
        print(
            "[converter] WARNING: No stat columns detected (expected PASSYD/RUSHYD/RECYD). Check your CSV headers."
        )
    else:
        if args.verbose:
            print("[converter] mapped stats -> canon:")
            for c in stat_cols:
                print(f"  - {c} -> {stat_map[c]}")

    # Build core frame
    core = df[[cols["player_name"], cols["pos"], cols["team"]]].copy()  # type: ignore[index]
    core.columns = ["player_name", "pos", "team"]

    # Preserve game string (if any) for output/derivation
    core["game"] = df[cols["game"]] if cols.get("game") else ""

    # Opponent column
    if cols.get("opponent"):
        core["opponent"] = df[cols["opponent"]].astype(str)
    elif cols.get("game"):
        opp: list[str] = []
        tcol = cols["team"]  # type: ignore[index]
        gcol = cols["game"]
        for _, row in df.iterrows():
            o = derive_opponent(row[tcol], row[gcol])  # type: ignore[index]
            opp.append(o if o else "")
        core["opponent"] = opp
        if args.verbose:
            bad = sum(1 for x in opp if not x)
            if bad:
                print(
                    f"[converter] note: {bad} rows could not derive opponent from GAME; left blank."
                )
    else:
        core["opponent"] = ""

    # Date/time (optional)
    if args.date:
        core["game_date"] = args.date
    else:
        core["game_date"] = df[cols["game_date"]] if cols.get("game_date") else ""
    core["kickoff_et"] = df[cols["kickoff_et"]] if cols.get("kickoff_et") else ""

    # Fixed columns
    core["league"] = args.league
    core["source"] = args.source

    # Build long rows per stat column
    parts = []
    for c in stat_cols:
        part = core.copy()
        part["stat_name"] = stat_map[c]
        part["projection"] = pd.to_numeric(df[c], errors="coerce")
        parts.append(part)

    if parts:
        out = pd.concat(parts, ignore_index=True)
        out = out.dropna(subset=["projection"])  # drop rows with non-numeric projections
    else:
        # No stats – emit headers only
        out = core.head(0).copy()
        out["stat_name"] = pd.Series(dtype="string")
        out["projection"] = pd.Series(dtype="float64")

    # Clean strings
    for s in [
        "player_name",
        "pos",
        "team",
        "opponent",
        "game",
        "game_date",
        "kickoff_et",
        "stat_name",
        "league",
        "source",
    ]:
        out[s] = out[s].astype(str).str.strip()

    # Column order for engine
    desired = [
        "player_name",
        "pos",
        "team",
        "opponent",
        "game",
        "game_date",
        "kickoff_et",
        "stat_name",
        "projection",
        "league",
        "source",
    ]
    # Ensure all exist then reorder
    for col in desired:
        if col not in out.columns:
            out[col] = ""
    out = out[desired]

    # Write
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    if args.verbose:
        print(f"[converter] wrote {len(out)} rows -> {out_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
