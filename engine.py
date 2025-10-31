from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# ---- Default menu ----
DEFAULT_ENGINE_MENU: list[tuple[str, str | None, float]] = [
    ("60+ Receiving Yards", "Receiving Yards", 60.0),
    ("80+ Rushing Yards", "Rushing Yards", 80.0),
    ("250+ Passing Yards", "Passing Yards", 250.0),
    ("4+ Receptions", "Receptions", 4.0),
    ("20+ Completions", "Completions", 20.0),
    ("32+ Passing Attempts", "Passing Attempts", 32.0),
    ("14+ Rush Attempts", "Rushing Attempts", 14.0),
    ("2+ Passing Touchdowns", "Passing TDs", 2.0),
    ("Passing Touchdowns", "Passing TDs", 1.0),
    ("Rush + Rec TDs", None, 1.0),
]

REQUIRED_COLS = {
    "player_name",
    "pos",
    "team",
    "opponent",
    "game_date",
    "kickoff_et",
    "stat_name",
    "projection",
    "source",
}


@dataclass(frozen=True)
class MenuItem:
    prop_name: str
    stat_name: str | None  # None for composite or when using legacy fallback
    threshold: float


def _to_menu(items: Sequence[tuple[str, str | None, float]]) -> list[MenuItem]:
    return [MenuItem(*t) for t in items]


# ----------------- Composites loader & evaluator -----------------
def _load_composites(path: str | None) -> list[dict]:
    """
    JSON schema:
    [
      {
        "name": "Rush + Rec Yards",
        "expr": "rush + rec",
        "vars": { "rush": "Rushing Yards", "rec": "Receiving Yards" },
        "missing_policy": "zero" | "propagate"
      },
      ...
    ]
    """
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Composites file not found: {p}")
    try:
        # tolerate BOM
        data = json.loads(p.read_text(encoding="utf-8-sig").lstrip("\ufeff"))
    except Exception as e:
        raise SystemExit(f"Failed to read composites JSON: {e}")
    out = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise SystemExit(f"Composite[{i}] must be an object: {item!r}")
        name = str(item.get("name") or "").strip()
        expr = str(item.get("expr") or "").strip()
        vars_map = item.get("vars") or {}
        policy = (item.get("missing_policy") or "zero").strip().lower()
        if not name or not expr or not isinstance(vars_map, dict):
            raise SystemExit(f"Composite[{i}] invalid keys. Need name/expr/vars.")
        if policy not in ("zero", "propagate"):
            raise SystemExit(f"Composite[{i}] invalid missing_policy: {policy}")
        out.append({"name": name, "expr": expr, "vars": vars_map, "missing_policy": policy})
    return out


def _evaluate_composites_inplace(
    wide: pd.DataFrame, composites: list[dict], verbose: bool = False
) -> None:
    """
    For each composite:
      - Build local variables as Series from wide[stat_name]
      - Apply missing policy
      - Safely eval arithmetic expression using a tiny whitelist:
        +, -, *, /, parentheses
        min(a,b), max(a,b)   # two-arg versions
        clamp(x, lo, hi)     # clip Series to [lo, hi]
      - Write result into wide[name]
    """
    if not composites or wide.empty:
        return

    def s_min(a: pd.Series, b: pd.Series) -> pd.Series:
        a = pd.to_numeric(a, errors="coerce")
        b = pd.to_numeric(b, errors="coerce")
        return pd.concat([a, b], axis=1).min(axis=1)

    def s_max(a: pd.Series, b: pd.Series) -> pd.Series:
        a = pd.to_numeric(a, errors="coerce")
        b = pd.to_numeric(b, errors="coerce")
        return pd.concat([a, b], axis=1).max(axis=1)

    def clamp(x: pd.Series, lo: float, hi: float) -> pd.Series:
        x = pd.to_numeric(x, errors="coerce")
        return x.clip(lower=float(lo), upper=float(hi))

    safe_funcs = {"min": s_min, "max": s_max, "clamp": clamp}

    for comp in composites:
        name = comp["name"]
        expr = comp["expr"]
        vars_map: dict[str, str] = comp["vars"]
        policy = comp["missing_policy"]

        # Build locals dict {var: Series}
        local_vars: dict[str, pd.Series] = {}
        for var, stat_col in vars_map.items():
            col = str(stat_col).strip()
            if col in wide.columns:
                s = wide[col]
            else:
                # column missing -> all NaN (float-safe)
                s = pd.Series(np.nan, index=wide.index, dtype="float64")

            # normalize to numeric and apply missing policy
            s = pd.to_numeric(s, errors="coerce")
            if policy == "zero":
                s = s.fillna(0.0)
            # else: keep NaNs to propagate

            local_vars[var] = s

        # Safe eval: only allow our functions and locals; no builtins.
        try:
            result = eval(expr, {"__builtins__": {}, **safe_funcs}, local_vars)  # type: ignore[eval-used]
        except Exception as e:
            raise SystemExit(f"Composite '{name}' failed to evaluate: {e}")

        result = pd.to_numeric(result, errors="coerce")
        wide[name] = result
        if verbose:
            print(f"[composite] computed '{name}' from expr='{expr}' (policy={policy})")


def _load_menu(path: str | None) -> list[MenuItem]:
    """Load menu from JSON or CSV. Falls back to DEFAULT_ENGINE_MENU.

    Tolerant JSON loader:
      - Accepts top-level list of items
      - Accepts object and extracts list under keys: menu/items/props/board/selections
      - BOM tolerant; empty-file safe
      - Skips invalid items with a warning instead of crashing
    """

    def _norm_item_from_dict(d) -> MenuItem | None:
        # common key variants
        prop = d.get("prop") or d.get("Prop") or d.get("name") or d.get("prop_name")
        stat = d.get("stat") or d.get("Stat") or d.get("stat_name")
        thr = d.get("threshold") or d.get("Threshold") or d.get("line") or d.get("limit")
        if prop is None or thr is None:
            return None
        try:
            return MenuItem(
                prop_name=str(prop),
                stat_name=(str(stat) if stat is not None else None),
                threshold=float(thr),
            )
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
                raise SystemExit(
                    f"Menu JSON must be a list (or object with a list field); got object with keys={keys}"
                )

        if not isinstance(data, list):
            raise SystemExit("Menu JSON must be a list of items.")

        out: list[MenuItem] = []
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
            print(
                f"[menu] loaded 0 items from {pth.name}; engine will likely produce an empty board."
            )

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


def _validate_df(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in projections: {sorted(missing)}")
    for col in [
        "player_name",
        "pos",
        "team",
        "opponent",
        "game_date",
        "kickoff_et",
        "stat_name",
        "source",
    ]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    df["projection"] = pd.to_numeric(df["projection"], errors="coerce")
    if "team_total" in df.columns:
        df["team_total"] = pd.to_numeric(df["team_total"], errors="coerce")
    if "spread" in df.columns:
        df["spread"] = pd.to_numeric(df["spread"], errors="coerce")
    return df


def build_board(
    long_df: pd.DataFrame,
    menu: Sequence[MenuItem | tuple[str, str | None, float]] | None = None,
    agg: str = "mean",
    composites: list[dict] | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    if long_df.empty:
        return pd.DataFrame(
            columns=[
                "Prop",
                "Player",
                "Pos",
                "Team",
                "Opp",
                "Projection",
                "Threshold",
                "Edge",
                "Team Total",
                "Spread",
                "Source",
            ]
        )

    menu_items: list[MenuItem] = (
        _to_menu(DEFAULT_ENGINE_MENU)
        if menu is None
        else [mi if isinstance(mi, MenuItem) else MenuItem(*mi) for mi in menu]
    )
    df = _validate_df(long_df.copy())

    index_cols = ["player_name", "pos", "team", "opponent", "game_date", "kickoff_et", "source"]
    if "team_total" in df.columns:
        index_cols.append("team_total")
    if "spread" in df.columns:
        index_cols.append("spread")

    aggfunc = {"mean": "mean", "median": "median", "max": "max"}[agg]
    wide = df.pivot_table(
        index=index_cols, columns="stat_name", values="projection", aggfunc=aggfunc, observed=False
    ).reset_index()
    wide.columns = [str(c).strip() for c in wide.columns]

    # Compute composites into 'wide'
    _evaluate_composites_inplace(wide, composites or [], verbose=verbose)

    rows: list[dict[str, object]] = []
    for _, r in wide.iterrows():
        rushing_tds = r.get("Rushing TDs", pd.NA)
        receiving_tds = r.get("Receiving TDs", pd.NA)

        for mi in menu_items:
            # Legacy special-case still supported for backward compatibility
            if mi.prop_name == "Rush + Rec TDs" and (
                not mi.stat_name or mi.stat_name not in r.index
            ):
                comp = 0.0
                if pd.notna(rushing_tds):
                    comp += float(rushing_tds)
                if pd.notna(receiving_tds):
                    comp += float(receiving_tds)
                proj = comp
            else:
                proj = (
                    r[mi.stat_name] if (mi.stat_name and mi.stat_name in r.index) else float("nan")
                )

            if pd.notna(proj):
                edge = float(proj) - float(mi.threshold)
                rows.append(
                    {
                        "Prop": mi.prop_name,
                        "Player": r["player_name"],
                        "Pos": r["pos"],
                        "Team": r["team"],
                        "Opp": r["opponent"],
                        "Projection": round(float(proj), 3),
                        "Threshold": float(mi.threshold),
                        "Edge": round(edge, 3),
                        "Team Total": pd.to_numeric(r.get("team_total", pd.NA), errors="coerce"),
                        "Spread": pd.to_numeric(r.get("spread", pd.NA), errors="coerce"),
                        "Source": r["source"],
                    }
                )

    out = pd.DataFrame.from_records(rows)
    if out.empty:
        return pd.DataFrame(
            columns=[
                "Prop",
                "Player",
                "Pos",
                "Team",
                "Opp",
                "Projection",
                "Threshold",
                "Edge",
                "Team Total",
                "Spread",
                "Source",
            ]
        )
    out = out.sort_values(
        by=["Prop", "Edge", "Team Total", "Player"],
        ascending=[True, False, False, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    return out


def _read_projections(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Projections file not found: {p}")
    try:
        df = pd.read_csv(p)
    except Exception as e:
        raise SystemExit(f"Failed to read projections CSV: {p} ({e})")
    return df


def _apply_filters(
    df: pd.DataFrame,
    game_date: str | None,
    sources: list[str] | None,
    pos: list[str] | None = None,
    team: list[str] | None = None,
    opp: list[str] | None = None,
) -> pd.DataFrame:
    out = df
    if game_date:
        out = out[out["game_date"].astype(str).str.strip() == str(game_date).strip()]
    if sources:
        srcs = {s.strip() for s in sources if s and str(s).strip()}
        if srcs:
            out = out[out["source"].isin(srcs)]
    if pos:
        poss = {p.strip() for p in pos if p and str(p).strip()}
        if poss:
            out = out[out["pos"].astype(str).str.strip().isin(poss)]
    if team:
        teams = {t.strip() for t in team if t and str(t).strip()}
        if teams:
            out = out[out["team"].astype(str).str.strip().isin(teams)]
    if opp:
        opps = {o.strip() for o in opp if o and str(o).strip()}
        if opps:
            out = out[out["opponent"].astype(str).str.strip().isin(opps)]
    return out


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
    cols = ["Prop", "Player", "Pos", "Team", "Opp", "Projection", "Threshold", "Edge", "Source"]
    if not board.empty:
        missing = [c for c in cols if c not in board.columns]
        if missing:
            print(f"[warn] board missing columns: {missing} (rows={len(board)})")
        keep = [c for c in cols if c in board.columns]
        if keep:
            board = board[keep + [c for c in board.columns if c not in keep]]

    board.to_csv(out_path, index=False)
    print(f"Wrote evaluation board -> {out_path} (rows={len(board)})")


def cli_ticket_ev(args: argparse.Namespace) -> None:
    """
    Temporary shim: ticket-ev lives in tools/ticket_ev.py.
    Keeps engine CLI working; if invoked, tries to delegate, else prints how to run it.
    """
    try:
        import importlib
        import sys

        tev = importlib.import_module("tools.ticket_ev")
        if hasattr(tev, "main"):
            argv = ["tools/ticket_ev.py"]
            if getattr(args, "provider_config", None):
                argv += ["--provider-config", args.provider_config]
            if getattr(args, "ticket", None):
                argv += ["--ticket", args.ticket]
            if getattr(args, "export", None):
                argv += ["--export", args.export]
            if getattr(args, "dist_export", None):
                argv += ["--dist-export", args.dist_export]
            sys.argv = argv
            return tev.main()
    except Exception:
        pass
    raise SystemExit(
        "ticket-ev moved: run directly:\n"
        "  python .\\tools\\ticket_ev.py --provider-config .\\cfg\\provider.pick6.json "
        "--ticket .\\data\\ticket.from_board.csv --export .\\out\\ticket_ev.csv "
        "--dist-export .\\out\\ticket_dist.csv"
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Minimal CFB/NFL engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_eval = sub.add_parser("evaluate", help="Evaluate projections to engine-menu board")
    ap_eval.add_argument("--league", required=True, choices=["cfb", "nfl"])
    ap_eval.add_argument("--projections", required=True)
    ap_eval.add_argument("--export", required=False, default=None)
    ap_eval.add_argument("--menu", required=False, default=None)
    ap_eval.add_argument(
        "--composites",
        required=False,
        default=None,
        help="Path to composites JSON (name/expr/vars)",
    )
    ap_eval.add_argument("--date", required=False, default=None)
    ap_eval.add_argument("--source", required=False, action="append")
    ap_eval.add_argument(
        "--pos", required=False, action="append", help="Filter: include positions (repeatable)"
    )
    ap_eval.add_argument(
        "--team", required=False, action="append", help="Filter: include teams (repeatable)"
    )
    ap_eval.add_argument(
        "--opp", required=False, action="append", help="Filter: include opponents (repeatable)"
    )
    ap_eval.add_argument(
        "--agg",
        choices=["mean", "median", "max"],
        default="mean",
        help="Aggregation for duplicate projections",
    )
    ap_eval.add_argument("--preview", type=int, default=0, help="Show first N rows of the board")
    ap_eval.add_argument("--dry-run", action="store_true", help="Preview only; do not write CSVs")
    ap_eval.add_argument("--verbose", action="store_true", help="Print row counts/stats")
    ap_eval.add_argument(
        "--summary-out", required=False, default=None, help="Optional compact CSV of top-K edges"
    )
    ap_eval.add_argument(
        "--summary-top", type=int, default=20, help="Rows to include in summary-out"
    )
    ap_eval.set_defaults(func=cli_evaluate)

    ap_tev = sub.add_parser("ticket-ev", help="Compute EV for a ticket")
    ap_tev.add_argument("--provider-config", required=True)
    ap_tev.add_argument("--ticket", required=True)
    ap_tev.add_argument("--export", required=True)
    ap_tev.add_argument("--dist-export", required=False, default=None)
    ap_tev.add_argument("--preview", type=int, default=0, help="Show top-N probability outcomes")
    ap_tev.add_argument("--dry-run", action="store_true", help="Preview only; do not write CSVs")
    ap_tev.set_defaults(func=cli_ticket_ev)

    return ap


def main() -> None:
    args = _build_arg_parser().parse_args()
    args.func(args)


__version__ = (
    (Path(__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip()
    if Path("VERSION").exists()
    else "0.0.0"
)

if __name__ == "__main__":
    main()
