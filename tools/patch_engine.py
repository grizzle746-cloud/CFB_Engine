import re
from pathlib import Path

p = Path("engine.py")
src = p.read_text(encoding="utf-8")

changed = False


def sub_once(pattern, repl, flags=re.DOTALL):
    global src, changed
    new, n = re.subn(pattern, repl, src, count=1, flags=flags)
    if n:
        src = new
        changed = True
    return n


# 1) Empty-board safety: return a headered DF instead of raw empty
sub_once(
    r"\n\s*if\s+out\.empty:\s*return\s+out\s*\n",
    """
    if out.empty:
        return pd.DataFrame(columns=[
            "Prop","Player","Pos","Team","Opp","Projection","Threshold",
            "Edge","Team Total","Spread","Source",
        ])
    \n""",
)

# 2) Menu JSON BOM-tolerant read + friendly error if object (wrong capture)
# Replace any json.loads(p.read_text(...)) in _load_menu JSON branch
sub_once(
    r"data\s*=\s*json\.loads\(\s*p\.read_text\(.*?\)\s*\)",
    r"data = json.loads(p.read_text(encoding='utf-8-sig').lstrip('\\ufeff'))",
)

# Insert object guard after the data= line (only if not present)
if "Menu JSON must be a list of items; got an object" not in src:
    src = re.sub(
        r"(if\s+p\.suffix\.lower\(\)\s*==\s*\"\.json\":\s*\n\s*data\s*=\s*json\.loads\(.*?\)\s*\n)",
        r"""\\1        if isinstance(data, dict):
            raise SystemExit("Menu JSON must be a list of items; got an object. You likely captured a non-offers JSON.")\n""",
        src,
        count=1,
        flags=re.DOTALL,
    )
    changed = True

# 3) Safer CSV write in cli_evaluate (guard missing cols)
sub_once(
    r"board\.to_csv\(out_path,\s*index=False\)",
    """# friendly column guard before writing
    cols = ["Prop","Player","Pos","Team","Opp","Projection","Threshold","Edge","Source"]
    missing = [c for c in cols if c not in board.columns]
    if missing:
        print(f"[warn] board missing columns: {missing} (rows={len(board)})")
    cols = [c for c in cols if c in board.columns]
    if cols:
        board = board[cols + [c for c in board.columns if c not in cols]]
    board.to_csv(out_path, index=False)""",
)

# 4) Sort: push NaNs last (more deterministic)
if 'na_position="last"' not in src:
    src = re.sub(r'kind="mergesort",', 'na_position="last", kind="mergesort",', src, count=1)
    changed = True

if changed:
    p.write_text(src, encoding="utf-8")
    print("Patch applied to engine.py")
else:
    print("Nothing to change; engine.py already patched")
