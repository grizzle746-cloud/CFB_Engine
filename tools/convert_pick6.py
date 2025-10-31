#!/usr/bin/env python3
"""
convert_pick6.py
Build a menu JSON for the engine from Pick6 payloads.

Accepts three shapes:
1) "DOM fallback" produced by the userscript: {"kind":"dom_cards","league":..., "items":[{"player_name","stat_name","threshold"}]}
2) Script-embedded blobs that still contain label + numeric line.
3) Future: native Pick6 offers JSON (we try to detect label/line pairs anyway).

Usage:
  python tools/convert_pick6.py --in inbox\\pick6_offers.json --out menus\\pick6_nfl.auto.json --league nfl --aliases data\aliases.statnames.json --debug-out out\\pick6_convert_debug.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# ------------ helpers


def _read_json_any(path: Path) -> Any:
    txt = path.read_text(encoding="utf-8-sig").lstrip("\ufeff")
    txt = txt.strip()
    # allow the userscript to send plain text JSON in string form
    return json.loads(txt)


def _load_aliases(path: Path | None) -> dict[str, str]:
    if not path or not path.exists():
        return {}
    data = _read_json_any(path)
    # make a lowercase map
    out: dict[str, str] = {}
    for k, v in (data or {}).items():
        out[str(k).strip().lower()] = str(v).strip()
    return out


# basic normalizations that catch common variations even if not in aliases
CANON_MAP = {
    r"^rush(?:ing)?\s*\+\s*rec(?:eiving)?\s*yds?$": "Rush + Rec Yards",
    r"^pass(?:ing)?\s*\+\s*rush(?:ing)?\s*yds?$": "Pass + Rush Yards",
    r"^rush(?:ing)?\s*\+\s*rec(?:eiving)?\s*tds?$": "Rush + Rec TDs",
    r"^receiv(?:e|ing)\s*yards?$": "Receiving Yards",
    r"^rush(?:|ing)\s*yards?$": "Rushing Yards",
    r"^pass(?:|ing)\s*yards?$": "Passing Yards",
    r"^receptions?$": "Receptions",
    r"^completions?$": "Completions",
    r"^passing\s*attempts?$": "Passing Attempts",
    r"^rushing\s*attempts?$": "Rushing Attempts",
    r"^passing\s*tds?$": "Passing TDs",
    r"^rushing\s*tds?$": "Rushing TDs",
    r"^receiving\s*tds?$": "Receiving TDs",
}
CANON_REGEX = [(re.compile(pat, re.I), canon) for pat, canon in CANON_MAP.items()]

STAT_KEYWORDS = (
    "receiv",
    "rush",
    "pass",
    "yard",
    "yards",
    "reception",
    "attempt",
    "completion",
    "td",
    "touchdown",
    "rush + rec",
    "pass + rush",
)

NUM_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _norm_stat(raw: str, aliases: dict[str, str]) -> str | None:
    if not raw:
        return None
    k = _clean_text(raw).lower()
    # try aliases first
    if k in aliases:
        return aliases[k]
    # apply built-in normalizers
    for rx, canon in CANON_REGEX:
        if rx.search(k):
            return canon
    # if it at least *looks* like a stat (contains our keywords), keep as-is
    if any(w in k for w in STAT_KEYWORDS):
        # title-case words, keep + and TDs uppercase
        s = _clean_text(raw)
        s = re.sub(r"\byds\b", "Yds", s, flags=re.I)
        s = s.title()
        s = s.replace("Tds", "TDs")
        return s
    return None


def _parse_threshold_from_label(label: str) -> float | None:
    """
    Catch labels like '60+ Receiving Yards' or '59.5 Receiving Yards'.
    """
    if not label:
        return None
    m = NUM_RE.search(label)
    if not m:
        return None
    try:
        val = float(m.group(0))
    except ValueError:
        return None
    return val


def _is_reasonable_line(x: float) -> bool:
    # Basic sanity to avoid balances and IDs:
    return 0 <= x <= 1000


# ------------ extractors


def _extract_pairs_dom_cards(
    data: dict[str, Any], aliases: dict[str, str]
) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    seen = set()
    for it in data.get("items", []):
        stat = _norm_stat(it.get("stat_name") or it.get("stat") or "", aliases)
        thr = it.get("threshold")
        if stat is None or thr is None:
            # try to parse from label if present
            lab = it.get("label") or it.get("prop") or ""
            if stat is None:
                stat = _norm_stat(lab, aliases)
            if thr is None:
                thr = _parse_threshold_from_label(lab)
        if stat is None or thr is None:
            continue
        try:
            f = float(thr)
        except Exception:
            continue
        if not _is_reasonable_line(f):
            continue
        key = (stat, f)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _extract_pairs_generic(obj: Any, aliases: dict[str, str]) -> list[tuple[str, float]]:
    """
    Walk an arbitrary JSON. For each object, try to find one stat-ish label and one numeric line.
    """
    out: list[tuple[str, float]] = []

    def walk(x: Any):
        if isinstance(x, dict):
            # gather text and numeric candidates inside this object
            labels: list[str] = []
            numbers: list[float] = []
            # collect from fields
            for k, v in x.items():
                k_l = str(k).lower()
                # candidate label fields
                if any(
                    w in k_l
                    for w in (
                        "label",
                        "market",
                        "marketname",
                        "stat",
                        "statname",
                        "title",
                        "subtitle",
                        "category",
                        "group",
                        "displayname",
                        "offerlabel",
                        "fulllabel",
                    )
                ):
                    if isinstance(v, str):
                        labels.append(v)
                # candidate numeric fields
                if k_l in (
                    "line",
                    "points",
                    "threshold",
                    "value",
                    "number",
                    "total",
                    "startingline",
                ):
                    try:
                        f = float(v)
                        if _is_reasonable_line(f):
                            numbers.append(f)
                    except Exception:
                        pass
            # also parse numbers from label text if needed
            parsed_from_label = []
            for lab in labels:
                val = _parse_threshold_from_label(lab)
                if val is not None and _is_reasonable_line(val):
                    parsed_from_label.append(val)
            # normalize labels to stat names
            stats = [s for s in (_norm_stat(l, aliases) for l in labels) if s]

            # form pairs
            cand_nums = numbers or parsed_from_label
            for sname in stats:
                for n in cand_nums:
                    out.append((sname, float(n)))

            # recurse
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for it in x:
                walk(it)

    walk(obj)
    # dedupe while preserving order
    seen = set()
    uniq: list[tuple[str, float]] = []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


# ------------ building menu


def _build_menu(pairs: Iterable[tuple[str, float]], min_count: int = 1) -> list[dict[str, Any]]:
    """
    pairs: list of (stat_name, threshold)
    min_count: require at least this many occurrences across the payload.
    """
    from collections import Counter

    cnt = Counter(pairs)
    items: list[dict[str, Any]] = []
    for (stat, thr), n in cnt.items():
        if n < min_count:
            continue
        # render "prop" like "60+ Receiving Yards"
        prop = (
            f"{thr:g}+ {stat}"
            if any(w in stat.lower() for w in ("yard", "reception", "attempt", "completion"))
            else f"{stat}"
        )
        items.append(
            {
                "prop": prop,
                "stat_name": stat,
                "threshold": float(thr),
                "min_legs": None,
                "max_legs": None,
            }
        )
    # stable sort: by stat, then threshold
    items.sort(key=lambda d: (d["stat_name"], d["threshold"]))
    return items


# ------------ CLI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in",
        dest="in_path",
        required=True,
        help="Input JSON (from userscript, DOM scrape, or offers).",
    )
    ap.add_argument("--out", dest="out_path", required=True, help="Output menu JSON path.")
    ap.add_argument("--league", choices=["nfl", "cfb"], required=True)
    ap.add_argument(
        "--aliases",
        dest="aliases",
        default=None,
        help="aliases.statnames.json (lowercase -> canonical).",
    )
    ap.add_argument(
        "--debug-out", dest="debug_out", default=None, help="Write detector debug JSON."
    )
    ap.add_argument(
        "--min-count", type=int, default=1, help="Require pairs to appear this many times."
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)
    aliases = _load_aliases(Path(args.aliases)) if args.aliases else {}

    data = _read_json_any(in_path)

    # 1) DOM fallback short-circuit
    if isinstance(data, dict) and data.get("kind") == "dom_cards":
        pairs = _extract_pairs_dom_cards(data, aliases)
        menu_items = _build_menu(pairs, min_count=args.min_count)
        if args.dry_run:
            print(f"[dry-run:dom] unique pairs kept={len(menu_items)} (min_count={args.min_count})")
            for it in menu_items[:30]:
                print(f"  - {it['prop']}")
            return
        out = {"menu": menu_items}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Wrote DOM menu -> {out_path} (items={len(menu_items)})")
        return

    # 2) Generic scan of arbitrary JSON
    pairs = _extract_pairs_generic(data, aliases)
    menu_items = _build_menu(pairs, min_count=args.min_count)

    # Debug info
    if args.debug_out:
        dbg = {
            "league": args.league,
            "total_pairs_found": len(pairs),
            "unique_pairs_kept": len(menu_items),
            "min_count": args.min_count,
            "sample_pairs": [{"stat": s, "threshold": t} for (s, t) in pairs[:50]],
        }
        Path(args.debug_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.debug_out).write_text(json.dumps(dbg, indent=2), encoding="utf-8")

    if args.dry_run:
        print(f"[dry-run] unique pairs kept={len(menu_items)} min_count={args.min_count}")
        for it in menu_items[:30]:
            print(f"  - {it['prop']}")
        return

    out = {"menu": menu_items}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote -> {out_path} (items={len(menu_items)})")


if __name__ == "__main__":
    main()
