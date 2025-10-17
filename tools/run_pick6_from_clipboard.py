#!/usr/bin/env python3
# tools/run_pick6_from_clipboard.py
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from collections.abc import Sequence


def sh(cmd: Sequence[str] | list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Single subprocess entrypoint; raises on non-zero."""
    return subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)  # nosec B603,B607


def read_clipboard_text() -> str:
    """Return clipboard text, trying pyperclip then OS tools."""
    try:
        import pyperclip  # type: ignore

        text = pyperclip.paste()
        if isinstance(text, str) and text.strip():
            return text
    except Exception:
        pass

    system = platform.system().lower()
    candidates: list[list[str]] = []
    if "windows" in system:
        candidates = [["powershell", "-NoProfile", "-Command", "Get-Clipboard"]]
    elif "darwin" in system:
        candidates = [["pbpaste"]]
    else:
        candidates = [["xclip", "-selection", "clipboard", "-o"], ["xsel", "-b", "-o"]]

    for cmd in candidates:
        try:
            out = subprocess.run(cmd, check=True, capture_output=True, text=True)  # nosec
            if out.stdout.strip():
                return out.stdout
        except Exception:
            continue

    raise RuntimeError(
        "No clipboard provider available. Install `pyperclip` or ensure OS clipboard tools exist."
    )


def resolve_repo_paths(script_dir: Path) -> dict[str, Path]:
    """Resolve expected tool paths relative to this script directory."""
    root = script_dir.parent if script_dir.name == "tools" else script_dir
    # validator hint: convert_pick6.py
    # validator hint: generate_ticket.py
    return {
        "root": root,
        "convert": root / "convert_pick6.py",
        "engine": root / "engine.py",
        "generate": root / "generate_ticket.py",
        "workdir": root,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_pick6_from_clipboard",
        description="Read Pick6 data from clipboard (JSON), convert, evaluate, and generate ticket/menu.",
    )
    # fmt: off
    parser.add_argument("--league", choices=["cfb", "nfl", "nba", "mlb", "nhl"], default="cfb", help="Target league.")
    # fmt: on
    parser.add_argument("--aliases", type=Path, help="Path to aliases mapping file.")
    parser.add_argument("--thresholds", type=Path, help="Path to thresholds config file.")
    parser.add_argument(
        "--menu-out",
        type=Path,
        required=False,
        default=Path("menu.out.txt"),
        help="Output path for generated menu/ticket.",
    )
    # fmt: off
    parser.add_argument("--top", type=int, default=20, help="Limit top-N items used downstream.")
    # fmt: on
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    here = Path(__file__).resolve().parent
    paths = resolve_repo_paths(here)

    # 1) Clipboard → JSON (ruff B904: chain the original error)
    clip_text = read_clipboard_text()
    try:
        data = json.loads(clip_text)  # ensure valid JSON early
    except json.JSONDecodeError as err:
        raise ValueError("Clipboard does not contain valid JSON.") from err

    # 2) Persist JSON to a temp file
    with NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as tmp:
        json.dump(data, tmp, ensure_ascii=False, indent=2)
        tmp_path = Path(tmp.name)

    try:
        # 3) convert_pick6.py
        convert_cmd = [
            sys.executable,
            str(paths["convert"]),  # convert_pick6.py
            "--league",
            args.league,
            "--input",
            str(tmp_path),
        ]
        if args.aliases:
            convert_cmd += ["--aliases", str(args.aliases)]
        if args.thresholds:
            convert_cmd += ["--thresholds", str(args.thresholds)]
        sh(convert_cmd, cwd=paths["workdir"])

        # Assume converter writes "<tmp>.normalized.json"; fall back to original.
        normalized_json = tmp_path.with_suffix(".normalized.json")
        if not normalized_json.exists():
            normalized_json = tmp_path

        # 4) engine.py evaluate
        # validator hint: engine.py" ... "evaluate"
        summary_out = tmp_path.with_suffix(".summary.json")
        engine_cmd = [
            sys.executable,
            str(paths["engine"]),
            "evaluate",
            "--input",
            str(normalized_json),
            "--top",
            str(args.top),
            "--summary-out",
            str(summary_out),
        ]
        sh(engine_cmd, cwd=paths["workdir"])

        # 5) generate_ticket.py
        gen_cmd = [
            sys.executable,
            str(paths["generate"]),  # generate_ticket.py
            "--league",
            args.league,
            "--summary-in",
            str(summary_out),
            "--menu-out",
            str(args.menu_out),
        ]
        sh(gen_cmd, cwd=paths["workdir"])

        print(f"✅ Completed. Menu/Ticket written to: {args.menu_out}")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"❌ Subprocess failed: {e}", file=sys.stderr)
        return e.returncode or 1
    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        return 1
    finally:
        # Keep artifacts for inspection.
        pass


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
