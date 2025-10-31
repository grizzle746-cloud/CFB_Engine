#!/usr/bin/env python3
"""
Snap a Pick6 menu JSON to projection team/opponent codes **without** collapsing players.
- Keeps ALL rows from the menu (dedups only exact duplicates)
- For each menu row, tries to replace team/opponent with the most-common pair
  found in the projections for that player (case-insensitive match).
- If no mapping is found, keeps the original team/opponent as-is.

Usage:
  python snap_menu_to_proj.py <proj_csv> <menu_in.json> <menu_out.json> [--strict]

Options:
  --strict : drop rows where we cannot find a team/opponent mapping in projections
            (default is to keep them with original values)
"""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())


def up(s: str) -> str:
    return (s or "").strip().upper()


def nk(*parts: str) -> str:
    return "|".join(norm(p) for p in parts)


def load_projections_csv(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            # normalize common fields
            r["player_name"] = (r.get("player_name") or "").strip()
            r["team"] = up(r.get("team"))
            opp = r.get("opponent")
            # guard against 'nan' literal strings from prior munging
            r["opponent"] = "" if (opp is None or str(opp).strip().lower() == "nan") else up(opp)
            r["stat_name"] = (r.get("stat_name") or "").strip()
            rows.append(r)
    return rows


def build_player_pair_index(proj_rows):
    """Return mapping: player_key -> Counter of (team, opponent) pairs, and overall stat set."""
    pairs = defaultdict(Counter)  # player_key -> Counter({(TEAM,OPP): count})
    stats = defaultdict(set)  # player_key -> set(stat_names)
    for r in proj_rows:
        pk = norm(r.get("player_name", ""))
        if not pk:
            continue
        t, o = up(r.get("team")), up(r.get("opponent"))
        if t:
            pairs[pk][(t, o)] += 1
        s = (r.get("stat_name") or "").strip()
        if s:
            stats[pk].add(s)
    return pairs, stats


def load_menu_json(path: Path):
    raw = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"❌ bad JSON in menu: {path}\n   {e}")
    if isinstance(data, dict):
        # allow single-object menus; convert to list
        data = [data]
    if not isinstance(data, list):
        raise SystemExit("❌ menu JSON should be a list (or a single object)")
    # normalize minimal shape
    out = []
    for r in data:
        out.append(
            {
                "player_name": (r.get("player_name") or "").strip(),
                "team": up(r.get("team")),
                "opponent": up(r.get("opponent")),
                "kickoff_et": (r.get("kickoff_et") or "").strip(),
                "stat_name": (r.get("stat_name") or "").strip(),
                "threshold": r.get("threshold"),
                "prop": (r.get("prop") or r.get("market") or r.get("stat_name") or "").strip(),
                "league": (r.get("league") or "").strip().lower() or None,
            }
        )
    return out


def snap_menu(proj_pairs, menu_rows, strict=False):
    kept, snapped, unmatched = 0, 0, 0
    out = []
    for r in menu_rows:
        kept += 1
        pk = norm(r.get("player_name", ""))
        # try to snap to the most common (team,opponent) pair in projections
        t, o = r.get("team"), r.get("opponent")
        if pk in proj_pairs and proj_pairs[pk]:
            # choose the most common pair
            (tt, oo), _cnt = proj_pairs[pk].most_common(1)[0]
            # override only if projections provide a team code
            if tt:
                t2, o2 = tt, oo or r.get("opponent")
                if up(t) != up(t2) or up(o) != up(o2):
                    r["team"], r["opponent"] = up(t2), up(o2)
                    snapped += 1
        else:
            if strict:
                # drop rows we cannot map
                kept -= 1
                unmatched += 1
                continue
            # non-strict: keep as-is
            if not t and not o:
                unmatched += 1
        out.append(r)

    # dedup exact duplicates only (keep different thresholds, etc.)
    seen = set()
    deduped = []
    for r in out:
        thr = r.get("threshold")
        try:
            thr_f = float(thr) if thr is not None else None
        except Exception:
            thr_f = None
        key = (
            nk(r.get("player_name"), r.get("stat_name")),
            up(r.get("team")),
            up(r.get("opponent")),
            thr_f,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)

    return deduped, kept, snapped, unmatched


def main():
    ap = argparse.ArgumentParser(
        description="Snap Pick6 menu to projections without collapsing players"
    )
    ap.add_argument("proj_csv", help="projections CSV (long format)")
    ap.add_argument("menu_in", help="menu JSON (array OR single object)")
    ap.add_argument("menu_out", help="output JSON")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="drop rows that cannot be mapped to a player in projections",
    )
    args = ap.parse_args()

    proj_csv = Path(args.proj_csv)
    menu_in = Path(args.menu_in)
    menu_out = Path(args.menu_out)

    proj_rows = load_projections_csv(proj_csv)
    pairs, _stats = build_player_pair_index(proj_rows)
    menu_rows = load_menu_json(menu_in)

    snapped_rows, kept, snapped, unmatched = snap_menu(pairs, menu_rows, strict=args.strict)

    menu_out.parent.mkdir(parents=True, exist_ok=True)
    menu_out.write_text(json.dumps(snapped_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"wrote snapped menu -> {menu_out} (rows={len(snapped_rows)}; kept={kept}; snapped={snapped}; unmatched={unmatched})"
    )


if __name__ == "__main__":
    main()
