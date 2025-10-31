from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd, **kw):
    print(">", " ".join(map(str, cmd)))
    res = subprocess.run(cmd, cwd=ROOT, capture_output=False, text=True, **kw)
    if res.returncode != 0:
        raise SystemExit(f"Command failed: {' '.join(map(str, cmd))}")
    return res


def main():
    ap = argparse.ArgumentParser(description="Coach flow: offers -> menu -> board -> ticket -> EV")
    ap.add_argument("--league", required=True, choices=["nfl", "cfb"])
    ap.add_argument(
        "--offers",
        default=None,
        help="Path to pick6_offers.json (default: inbox/pick6_offers.json)",
    )
    ap.add_argument(
        "--projections", default=None, help="Path to projections CSV (default: data/<league>.csv)"
    )
    ap.add_argument("--top", type=int, default=6, help="Legs to select (default: 6)")
    ap.add_argument("--void-prob", type=float, default=0.0)
    args = ap.parse_args()

    league = args.league.lower()
    offers = Path(args.offers) if args.offers else (ROOT / "inbox" / "pick6_offers.json")
    projections = Path(args.projections) if args.projections else (ROOT / "data" / f"{league}.csv")
    menu_out = ROOT / "menus" / f"pick6_{league}.auto.json"
    debug_out = ROOT / "out" / "pick6_convert_debug.json"
    composites = ROOT / "composites" / "pick6_composites.json"
    board_out = ROOT / "out" / f"board_{league}.csv"
    board_sum = ROOT / "out" / f"board_{league}_summary.csv"
    ticket_csv = ROOT / "data" / "ticket.from_board.csv"
    provider_cfg = ROOT / "cfg" / "provider.pick6.json"
    dist_out = ROOT / "out" / "ticket_dist.csv"
    ev_out = ROOT / "out" / "ticket_ev.csv"
    aliases = ROOT / "data" / "aliases.statnames.json"

    # 1) Convert offers -> menu
    if not offers.exists():
        raise SystemExit(f"Offers JSON not found: {offers}. Capture via userscript first.")
    (ROOT / "menus").mkdir(parents=True, exist_ok=True)
    (ROOT / "out").mkdir(parents=True, exist_ok=True)
    run(
        [
            PY,
            str(ROOT / "tools" / "convert_pick6.py"),
            "--in",
            str(offers),
            "--out",
            str(menu_out),
            "--league",
            league,
            "--aliases",
            str(aliases),
            "--debug-out",
            str(debug_out),
        ]
    )

    # 2) Evaluate -> board
    if not projections.exists():
        raise SystemExit(
            f"Projections CSV not found: {projections}. Post via projections userscript or place file."
        )
    eval_cmd = [
        PY,
        str(ROOT / "engine.py"),
        "evaluate",
        "--league",
        league,
        "--projections",
        str(projections),
        "--menu",
        str(menu_out),
        "--export",
        str(board_out),
        "--summary-out",
        str(board_sum),
        "--summary-top",
        "50",
        "--agg",
        "mean",
    ]
    if composites.exists():
        eval_cmd += ["--composites", str(composites)]
    run(eval_cmd)

    # 3) Generate ticket from board
    run(
        [
            PY,
            str(ROOT / "tools" / "generate_ticket.py"),
            "--board",
            str(board_out),
            "--top",
            str(args.top),
            "--void-prob",
            str(args.void_prob),
            "--out",
            str(ticket_csv),
        ]
    )

    # 4) EV (conservative floor)
    run(
        [
            PY,
            str(ROOT / "engine.py"),
            "ticket-ev",
            "--provider-config",
            str(provider_cfg),
            "--ticket",
            str(ticket_csv),
            "--export",
            str(ev_out),
            "--dist-export",
            str(dist_out),
        ]
    )

    print("\n✔ Coach flow complete")
    print(f"Menu:     {menu_out}")
    print(f"Board:    {board_out}")
    print(f"Summary:  {board_sum}")
    print(f"Ticket:   {ticket_csv}")
    print(f"EV:       {ev_out}")
    print(f"Dist:     {dist_out}")


if __name__ == "__main__":
    main()
