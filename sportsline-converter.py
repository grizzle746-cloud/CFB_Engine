#!/usr/bin/env python3
r"""
NFL Sportsline CSV -> Engine Long Format Converter (enhanced)

- NFL-only; league fixed to 'nfl'
- Maps yards + extra stats if present:
    PASSYD  -> Passing Yards
    RUSHYD  -> Rushing Yards
    RECYD   -> Receiving Yards
    PASS_TD/PASS_TDS/PTD -> Passing TDs
    RUSH_TD/RUSH_TDS/RTD -> Rushing TDs
    REC/RECEPTIONS       -> Receptions
- Opponent derived from GAME (e.g. "MIN@CLE", "KC - JAC", "DAL vs NYJ")
- If --date omitted, attempts to infer from filename (YYYYMMDD or MM_DD_YYYY)
- Output columns (long format):
  player_name,pos,team,opponent,game,game_date,kickoff_et,stat_name,projection,league,source
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

# ---------------- Config ----------------
STAT_MAP: dict[str, str] = {
    # yards
    "PASSYD": "Passing Yards",
    "RUSHYD": "Rushing Yards",
    "RECYD": "Receiving Yards",
    # TDs
    "PASS_TD": "Passing TDs",
    "PASS_TDS": "Passing TDs",
    "PTD": "Passing TDs",
    "RUSH_TD": "Rushing TDs",
    "RUSH_TDS": "Rushing TDs",
    "RTD": "Rushing TDs",
    # receptions
    "REC": "Receptions",
    "RECEPTIONS": "Receptions",
}

IDENTITY_COLS = ["PLAYER", "POS", "TEAM", "GAME"]

# ---------------- Helpers ----------------


def parse_matchup(game_str: object) -> tuple[str | None, str | None]:
    """Return (away, home) like (DAL, NYJ) if recognizable, else (None, None)."""
    if not isinstance(game_str, str):
        return (None, None)
    s = re.sub(r"\s+", " ", game_str.strip().upper())
    s = (
        s.replace("VS.", "VS")
        .replace(" V ", " VS ")
        .replace(" AT ", " @ ")
        .replace("—", " - ")
        .replace("-", " - ")
    )
    m = re.search(r"\b([A-Z]{2,4})\s*@\s*([A-Z]{2,4})\b", s)
    if m:
        return (m.group(1), m.group(2))
    m = re.search(r"\b([A-Z]{2,4})\s*VS\s*([A-Z]{2,4})\b", s)
    if m:
        return (m.group(1), m.group(2))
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
    return None


def infer_date_from_filename(path: Path) -> str:
    """Try to infer YYYY-MM-DD from filename: supports YYYYMMDD or MM_DD_YYYY."""
    name = path.name
    m = re.search(r"(\d{4})(\d{2})(\d{2})", name)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = re.search(r"(\d{1,2})[ _-](\d{1,2})[ _-](\d{4})", name)
    if m:
        mm, dd, yyyy = m.groups()
        return f"{yyyy}-{int(mm):02d}-{int(dd):02d}"
    return ""


# ---------------- Main ----------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert NFL Sportsline CSV -> engine long format")
    ap.add_argument("--in", dest="in_path", required=True, help="Input Sportsline CSV path")
    ap.add_argument("--out", dest="out_path", required=True, help="Output long-format CSV path")
    ap.add_argument(
        "--date",
        required=False,
        help="YYYY-MM-DD date (optional; inferred from filename if omitted)",
    )
    ap.add_argument("--source", default="Sportsline", help="Source label (default: Sportsline)")
    ap.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = ap.parse_args()

    inp = Path(args.in_path)
    if not inp.exists():
        raise SystemExit(f"Input CSV not found: {inp}")

    try:
        df = pd.read_csv(inp, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(inp, encoding_errors="ignore")

    # Validate required columns are present
    missing = [c for c in IDENTITY_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required identity col(s): {missing}. Found: {list(df.columns)}")

    if args.verbose:
        print(f"[converter] read {len(df)} rows from {inp.name}")

    # Build core frame
    core = df[["PLAYER", "POS", "TEAM", "GAME"]].copy()
    core.columns = ["player_name", "pos", "team", "game"]

    # Opponent from matchup
    core["opponent"] = [
        derive_opponent(t, g) or "" for t, g in zip(core["team"], core["game"], strict=False)
    ]

    # Date/time
    game_date = args.date or infer_date_from_filename(inp)
    core["game_date"] = game_date
    core["kickoff_et"] = ""
    core["league"] = "nfl"
    core["source"] = args.source

    # Build long by stats present
    parts: list[pd.DataFrame] = []
    for col, canon in STAT_MAP.items():
        if col not in df.columns:
            continue
        part = core.copy()
        part["stat_name"] = canon
        part["projection"] = pd.to_numeric(df[col], errors="coerce")
        parts.append(part)

    if not parts:
        out = core.head(0).copy()
        out["stat_name"] = pd.Series(dtype="string")
        out["projection"] = pd.Series(dtype="float64")
    else:
        out = pd.concat(parts, ignore_index=True)
        out = out.dropna(subset=["projection"])  # drop rows without numeric projection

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

    # Reorder / ensure columns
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
    for c in desired:
        if c not in out.columns:
            out[c] = ""
    out = out[desired]

    # Write
    outp = Path(args.out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(outp, index=False)

    if args.verbose:
        print(f"[converter] wrote {len(out)} rows -> {outp}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
