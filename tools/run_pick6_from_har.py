#!/usr/bin/env python3
# file: scripts/pick6_from_har.py
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from collections.abc import Sequence

from tools.har_utils import extract_offers_blob_from_har


def sh(cmd: Sequence[str]) -> None:
    """Run command, stream outputs, fail fast on non-zero exit.
    Why: keep subprocess UX consistent and fail early."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.stdout:
        print(p.stdout, end="")
    if p.stderr:
        print(p.stderr, end="")
    if p.returncode:
        raise SystemExit(f"Command failed: {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run Pick6 from a HAR export (no DevTools copy/paste)."
    )
    ap.add_argument("--har", required=True, help="Path to HAR file (Save all as HAR… with content)")
    ap.add_argument("--league", required=True, choices=["nfl", "cfb"])
    ap.add_argument("--aliases", help="team alias CSV")
    ap.add_argument("--thresholds", help="JSON thresholds map")
    ap.add_argument("--menu-out", help="optional explicit menu output path")
    ap.add_argument("--composites", help="composites JSON")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--void-prob", type=float, default=0.0)  # kept for CLI compatibility
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    root = Path(__file__).resolve().parent.parent
    py = sys.executable
    conv = root / "tools" / "convert_pick6.py"

    har_path = Path(args.har)
    if not har_path.is_file():
        raise SystemExit(f"HAR not found: {har_path}")

    try:
        raw = extract_offers_blob_from_har(har_path)
    except Exception as e:
        raise SystemExit(f"Failed to extract offers blob from HAR: {har_path}") from e

    if not isinstance(raw, str) or not raw.strip():
        raise SystemExit("HAR did not contain a Pick6 offers JSON payload.")

    try:
        json.loads(raw)
    except Exception as e:
        raise SystemExit("HAR did not contain a valid Pick6 offers JSON payload.") from e

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        menu_out = (
            Path(args.menu_out)
            if args.menu_out
            else (root / "menus" / f"pick6_{args.league}.auto.json")
        )
        menu_out.parent.mkdir(parents=True, exist_ok=True)

        print(f"[1/4] Converting HAR → {menu_out}")
        cmd = [py, str(conv), "--in", tmp_path, "--out", str(menu_out), "--league", args.league]
        if args.aliases:
            cmd += ["--aliases", args.aliases]
        if args.thresholds:
            cmd += ["--thresholds", args.thresholds]
        sh(cmd)

        out_dir = root / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        board_csv = out_dir / f"board_{args.league}.csv"
        summary_csv = out_dir / f"board_{args.league}_summary.csv"

        print(f"[2/4] Evaluate → {board_csv}")
        eval_cmd = [
            py,
            str(root / "engine.py"),
            "evaluate",
            "--menu",
            str(menu_out),
            "--league",
            args.league,
            "--export",
            str(board_csv),
            "--summary-out",
            str(summary_csv),
            "--summary-top",
            str(args.top),
        ]
        if args.composites:
            eval_cmd += ["--composites", str(Path(args.composites))]
        # If engine.py supports it, pass through:
        # if args.void_prob is not None:
        #     eval_cmd += ["--void-prob", str(args.void_prob)]
        sh(eval_cmd)

        ticket_csv = root / "data" / "ticket.from_board.csv"
        ticket_csv.parent.mkdir(parents=True, exist_ok=True)
        print(f"[3/4] Ticket → {ticket_csv}")
        sh(
            [
                py,
                str(root / "tools" / "generate_ticket.py"),
                "--board",
                str(board_csv),
                "--out",
                str(ticket_csv),
            ]
        )

        print("[4/4] Done.")
    finally:
        if tmp_path:
            with suppress(Exception):
                Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
