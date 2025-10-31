import re
from pathlib import Path

p = Path("engine.py")
src = p.read_text(encoding="utf-8")

pat_start = re.compile(
    r"\ndef\s+cli_evaluate\(\s*args:\s*argparse\.Namespace\s*\)\s*->\s*None:\s*\n", re.DOTALL
)
m = pat_start.search(src)
if not m:
    raise SystemExit("Could not find cli_evaluate(args: argparse.Namespace) in engine.py")

# Find end: next def _build_arg_parser (or next def main as fallback)
end_match = re.search(r"\ndef\s+_build_arg_parser\(", src[m.end() :])
if not end_match:
    end_match = re.search(r"\ndef\s+main\(", src[m.end() :])
if not end_match:
    raise SystemExit("Could not find end of cli_evaluate block")

start = m.start()
end = m.end() + end_match.start()

new_func = r"""
def cli_evaluate(args: argparse.Namespace) -> None:
    df = _read_projections(args.projections)
    df = _validate_df(df)

    if df.empty:
        raise SystemExit("Projections CSV is empty after validation.")

    # Optional filtering for convenience.
    df = _apply_filters(df, getattr(args, "date", None), getattr(args, "source", None))

    if df.empty:
        raise SystemExit("No rows left after applying filters (date/source).")

    # Menu (BOM tolerant)
    menu = _load_menu(getattr(args, "menu", None))

    # Build board
    board = build_board(df, menu)

    # Dry-run / preview (do not write files)
    if getattr(args, "dry_run", False):
        prev = int(getattr(args, "preview", 10) or 10)
        try:
            print(board.head(prev).to_string(index=False))
        except Exception:
            print(board.head(prev))
        print(f"[dry-run] rows={len(board)}")
        return

    out_path = Path(args.export)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Friendly column guard before writing
    cols = ["Prop","Player","Pos","Team","Opp","Projection","Threshold","Edge","Source"]
    if not board.empty:
        missing = [c for c in cols if c not in board.columns]
        if missing:
            print(f"[warn] board missing columns: {missing} (rows={len(board)})")
        keep = [c for c in cols if c in board.columns]
        if keep:
            board = board[keep + [c for c in board.columns if c not in keep]]

    board.to_csv(out_path, index=False)
    print(f"Wrote evaluation board -> {out_path} (rows={len(board)})")
"""

# splice new function
patched = src[:start] + "\n" + new_func.strip("\n") + "\n\n" + src[end:]
p.write_text(patched, encoding="utf-8")
print("cli_evaluate() replaced successfully.")
