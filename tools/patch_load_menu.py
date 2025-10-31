import re
from pathlib import Path

p = Path("engine.py")
src = p.read_text(encoding="utf-8")

m = re.search(r"\ndef\s+_load_menu\([^)]*\):\s*\n", src)
if not m:
    raise SystemExit("Could not find def _load_menu(")

# Find end of function: next `def _validate_df(` as anchor
end = re.search(r"\ndef\s+_validate_df\(", src[m.end() :])
if not end:
    raise SystemExit("Could not find end anchor (def _validate_df).")

start_idx = m.start()
end_idx = m.end() + end.start()

new_func = r"""
def _load_menu(path: Optional[str]) -> List[MenuItem]:
    \"\"\"Load menu from JSON or CSV. Falls back to DEFAULT_ENGINE_MENU.

    Tolerant JSON loader:
      - Accepts top-level list of items
      - Accepts object and extracts list under keys: menu/items/props/board/selections
      - BOM tolerant; empty-file safe
      - Skips invalid items with a warning instead of crashing
    \"\"\"
    def _norm_item_from_dict(d) -> Optional[MenuItem]:
        # common key variants
        prop = d.get("prop") or d.get("Prop") or d.get("name") or d.get("prop_name")
        stat = d.get("stat") or d.get("Stat") or d.get("stat_name")
        thr  = d.get("threshold") or d.get("Threshold") or d.get("line") or d.get("limit")
        if prop is None or thr is None:
            return None
        try:
            return MenuItem(prop_name=str(prop),
                            stat_name=(str(stat) if stat is not None else None),
                            threshold=float(thr))
        except Exception:
            return None

    if not path:
        return _to_menu(DEFAULT_ENGINE_MENU)

    pth = Path(path)
    if not pth.exists():
        raise SystemExit(f"Menu file not found: {pth}")

    suffix = pth.suffix.lower()
    if suffix == ".json":
        txt = pth.read_text(encoding="utf-8-sig").lstrip("\\ufeff").strip()
        data = [] if not txt else json.loads(txt)

        # normalize top-level
        if isinstance(data, dict):
            for key in ("menu", "items", "props", "board", "selections"):
                seq = data.get(key)
                if isinstance(seq, list):
                    data = seq
                    break
            else:
                keys = list(data.keys())[:10]
                raise SystemExit(f"Menu JSON must be a list (or object with a list field); got object with keys={keys}")

        if not isinstance(data, list):
            raise SystemExit("Menu JSON must be a list of items.")

        out: List[MenuItem] = []
        bad = 0
        for it in data:
            mi = None
            if isinstance(it, dict):
                mi = _norm_item_from_dict(it)
            elif isinstance(it, (list, tuple)) and len(it) == 3:
                prop, stat, thr = it
                try:
                    mi = MenuItem(str(prop), (str(stat) if stat is not None else None), float(thr))
                except Exception:
                    mi = None
            else:
                mi = None

            if mi is None:
                bad += 1
            else:
                out.append(mi)

        if bad:
            print(f"[menu] skipped {bad} invalid item(s) while reading {pth.name}")
        if not out:
            print(f"[menu] loaded 0 items from {pth.name}; engine will likely produce an empty board.")

        return out

    if suffix in (".csv", ".tsv"):
        df = pd.read_csv(pth)
        cols = {c.lower(): c for c in df.columns}
        need = {"prop", "threshold"}
        if not need.issubset(cols):
            raise SystemExit(f"Menu CSV must include columns: {sorted(need)}")
        prop_col = cols["prop"]
        thr_col = cols["threshold"]
        stat_col = cols.get("stat")
        out = [
            MenuItem(
                prop_name=str(r[prop_col]),
                stat_name=(str(r[stat_col]) if (stat_col and pd.notna(r[stat_col])) else None),
                threshold=float(r[thr_col]),
            )
            for _, r in df.iterrows()
        ]
        if not out:
            print(f"[menu] CSV has headers but 0 usable rows: {pth.name}")
        return out

    raise SystemExit(f"Unsupported menu file type: {pth.suffix} (use .json or .csv)")
"""

patched = src[:start_idx] + "\n" + new_func.strip("\n") + "\n\n" + src[end_idx:]
p.write_text(patched, encoding="utf-8")
print("Replaced _load_menu with tolerant version.")
