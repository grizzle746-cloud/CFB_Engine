#!/usr/bin/env python3
"""
convert_pick6_v2.py
Turn Pick6 JSON (various shapes) into an engine menu.

Input it can handle:
- DOM-scraped cards (from the userscript)  -> best
- 'Offers' style lists (flat-ish)          -> good
- “state blobs” / table-like arrays        -> best-effort: pulls any labels + numbers it can find

Output: {"league": "...", "items": [{"prop": "...", "stat": "...", "threshold": 0.0}, ...]}
"""

import argparse
import json
import math
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# ---------------------------
# Helpers
# ---------------------------

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _read_json_any(path: Path) -> Any:
    txt = path.read_text(encoding="utf-8-sig").lstrip("\ufeff").strip()
    if not txt:
        raise ValueError(f"{path} is empty")
    return json.loads(txt)


def _to_float(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        m = _NUM_RE.search(x.replace(",", ""))
        if m:
            try:
                return float(m.group(0))
            except Exception:
                return None
    return None


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _canonical_stat(raw: str, aliases: dict[str, str]) -> str | None:
    s = _norm_text(raw)
    # direct alias hit
    if s in aliases:
        return aliases[s]
    # light heuristics
    if "receiving yards" in s or (("rec" in s or "receiv" in s) and "yard" in s):
        return "Receiving Yards"
    if "rushing yards" in s or ("rush" in s and "yard" in s):
        return "Rushing Yards"
    if "passing yards" in s or ("pass" in s and "yard" in s):
        return "Passing Yards"
    if "receptions" in s:
        return "Receptions"
    if "completions" in s:
        return "Completions"
    if "passing attempts" in s or ("pass" in s and "attempt" in s):
        return "Passing Attempts"
    if "rushing attempts" in s or ("rush" in s and "attempt" in s):
        return "Rushing Attempts"
    if "passing tds" in s or ("pass" in s and "td" in s):
        return "Passing TDs"
    if "rushing tds" in s or ("rush" in s and "td" in s):
        return "Rushing TDs"
    if "receiving tds" in s or (("rec" in s or "receiv" in s) and "td" in s):
        return "Receiving TDs"
    return None


def _format_prop(stat: str, threshold: float) -> str:
    # 60.0 -> "60", 60.5 -> "60.5"
    val = f"{threshold:.1f}".rstrip("0").rstrip(".")
    return f"{val}+ {stat}"


def _walk(node: Any) -> Iterable[dict[str, Any]]:
    """Yield dict-like nodes recursively."""
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def _collect_text_candidates(d: dict[str, Any]) -> list[str]:
    keys_of_interest = {
        "label",
        "market",
        "marketname",
        "stat",
        "statname",
        "category",
        "subcategory",
        "metric",
        "displayname",
        "name",
        "title",
        "subtitle",
        "group",
        "offerlabel",
        "marketlabel",
        "marketpillname",
    }
    out = []
    for k, v in d.items():
        if isinstance(v, str):
            kk = _norm_text(k)
            # keep attractive fields OR values that *look* like stat names
            if kk in keys_of_interest or any(
                x in _norm_text(v)
                for x in (
                    "yard",
                    "yd",
                    "td",
                    "touchdown",
                    "reception",
                    "attempt",
                    "completion",
                    "pass",
                    "rush",
                    "receiv",
                )
            ):
                out.append(v)
    return out


def _collect_numeric_candidates(d: dict[str, Any]) -> list[float]:
    # common keys that represent thresholds/lines
    keys = {
        "line",
        "lines",
        "threshold",
        "value",
        "total",
        "overunder",
        "statthreshold",
        "hilo",
        "linevalue",
        "number",
    }
    vals: list[float] = []
    for k, v in d.items():
        if _norm_text(k) in keys:
            if isinstance(v, (list, tuple)):
                for it in v:
                    f = _to_float(it)
                    if f is not None:
                        vals.append(f)
            else:
                f = _to_float(v)
                if f is not None:
                    vals.append(f)
        # Also scan any string values for embedded numbers
        if isinstance(v, str):
            for m in _NUM_RE.findall(v.replace(",", "")):
                try:
                    vals.append(float(m))
                except Exception:
                    pass
    return vals


def _dedupe_close(values: Iterable[float], tol: float = 1e-6) -> list[float]:
    out: list[float] = []
    for x in sorted(set(round(v, 3) for v in values)):
        if not out or abs(out[-1] - x) > tol:
            out.append(x)
    return out


# ---------------------------
# Extractors (by shape)
# ---------------------------


def _extract_from_dom_cards(root: Any, aliases: dict[str, str]) -> list[tuple[str, float]]:
    """
    Best case: userscript DOM scrape produced something like:
    {"cards":[{"player":"...","stat":"Receiving Yards","line":59.5, ...}, ...]}
    Return list of (canon_stat, threshold)
    """
    out: list[tuple[str, float]] = []
    cards = None
    if isinstance(root, dict):
        if isinstance(root.get("cards"), list):
            cards = root["cards"]
        elif (
            "data" in root
            and isinstance(root["data"], dict)
            and isinstance(root["data"].get("cards"), list)
        ):
            cards = root["data"]["cards"]

    if not cards:
        return out

    for c in cards:
        if not isinstance(c, dict):
            continue
        # prefer explicit fields
        raw_stat = c.get("stat") or c.get("market") or c.get("category") or c.get("metric")
        thr = _to_float(
            c.get("line")
            or c.get("threshold")
            or c.get("value")
            or c.get("total")
            or c.get("overUnder")
        )
        if raw_stat and thr is not None:
            stat = _canonical_stat(str(raw_stat), aliases)
            if stat:
                out.append((stat, thr))
            continue

        # fallback: heuristic from text
        texts = _collect_text_candidates(c)
        nums = _collect_numeric_candidates(c)
        if not nums:
            continue
        for t in texts:
            stat = _canonical_stat(t, aliases)
            if stat:
                for thr in nums:
                    out.append((stat, thr))
                break

    return out


def _extract_from_flat_offers(root: Any, aliases: dict[str, str]) -> list[tuple[str, float]]:
    """
    Flat-ish API: look everywhere for stat-like text + numeric thresholds.
    """
    out: list[tuple[str, float]] = []
    for d in _walk(root):
        texts = _collect_text_candidates(d)
        nums = _collect_numeric_candidates(d)
        if not nums or not texts:
            continue
        # pick the first text that canonicalizes
        stat = None
        for t in texts:
            stat = _canonical_stat(t, aliases)
            if stat:
                break
        if not stat:
            continue
        for thr in nums:
            out.append((stat, thr))
    return out


def _extract_best_effort(root: Any, aliases: dict[str, str]) -> list[tuple[str, float]]:
    """
    Catch-all for “table-ish” state blobs. Same idea as flat_offers but with looser filtering.
    """
    return _extract_from_flat_offers(root, aliases)


# ---------------------------
# Main
# ---------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True, help="Pick6 JSON file you saved")
    ap.add_argument("--out", dest="out_path", required=True, help="Menu JSON to write")
    ap.add_argument("--league", choices=["nfl", "cfb"], required=True)
    ap.add_argument(
        "--aliases", default=None, help="JSON map of label -> canonical stat (optional)"
    )
    ap.add_argument("--debug-out", default=None, help="Write a small debug JSON (optional)")
    ap.add_argument(
        "--min-count", type=int, default=1, help="Keep thresholds seen at least this many times"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="Parse and print summary, do not write menu"
    )
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out_path)

    # aliases (defaults + optional file)
    aliases: dict[str, str] = {
        "receiving yards": "Receiving Yards",
        "rushing yards": "Rushing Yards",
        "passing yards": "Passing Yards",
        "receptions": "Receptions",
        "completions": "Completions",
        "passing attempts": "Passing Attempts",
        "rushing attempts": "Rushing Attempts",
        "passing tds": "Passing TDs",
        "rushing tds": "Rushing TDs",
        "receiving tds": "Receiving TDs",
    }
    if args.aliases:
        try:
            extra = _read_json_any(Path(args.aliases))
            if isinstance(extra, dict):
                for k, v in extra.items():
                    aliases[_norm_text(str(k))] = str(v)
        except Exception as e:
            print(f"[warn] could not read aliases: {e}", file=sys.stderr)

    root = _read_json_any(in_path)

    # Choose extractor
    pairs: list[tuple[str, float]] = []
    pairs += _extract_from_dom_cards(root, aliases)
    if not pairs:
        pairs += _extract_from_flat_offers(root, aliases)
    if not pairs:
        pairs += _extract_best_effort(root, aliases)

    # Aggregate thresholds per canonical stat
    by_stat: dict[str, list[float]] = {}
    for stat, thr in pairs:
        if thr is None or math.isnan(thr):
            continue
        # drop tiny / obviously-not-lines numbers (e.g., balances, ids)
        if thr < 0 or thr > 5000:
            continue
        by_stat.setdefault(stat, []).append(thr)

    items: list[dict[str, Any]] = []
    debug_payload = {"league": args.league, "found_pairs_raw": len(pairs), "stats": {}}

    for stat, vals in by_stat.items():
        # frequency filter
        counts: dict[float, int] = {}
        for v in vals:
            v_ = round(float(v), 1)
            counts[v_] = counts.get(v_, 0) + 1
        kept: list[float] = [v for v, c in counts.items() if c >= args.min_count]
        kept = _dedupe_close(kept)

        debug_payload["stats"][stat] = {"total_seen": len(vals), "kept": kept}

        for thr in kept:
            items.append({"prop": _format_prop(stat, thr), "stat": stat, "threshold": float(thr)})

    menu = {
        "league": args.league,
        "items": sorted(items, key=lambda x: (x["stat"], x["threshold"])),
    }

    if args.debug_out:
        try:
            Path(args.debug_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.debug_out).write_text(json.dumps(debug_payload, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[warn] could not write debug: {e}", file=sys.stderr)

    if args.dry_run:
        print(
            f"[dry-run] stats detected: {len(by_stat)} | items={len(menu['items'])} | min_count={args.min_count}"
        )
        for it in menu["items"][:30]:
            print(f"  - {it['prop']}  -> stat={it['stat']}  thr={it['threshold']}")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(menu, indent=2), encoding="utf-8")
    print(f"Wrote menu -> {out_path} (items={len(menu['items'])})")


if __name__ == "__main__":
    main()
