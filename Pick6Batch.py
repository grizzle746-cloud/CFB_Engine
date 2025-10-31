import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    import FreeSimpleGUI as sg
except ImportError:
    raise SystemExit("PySimpleGUI not installed. In venv: pip install PySimpleGUI")

REPO = Path(__file__).resolve().parent
PY = sys.executable
ENGINE = str(REPO / "engine.py")
DEF = {
    "league": "cfb",
    "date": "2025-10-04",
    "source": "Sportsline",
    "composites": str(REPO / "pick6_composites.json"),
    "out_dir": str(REPO / "out"),
}
DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")
sg.theme("SystemDefaultForReal")


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def guess_date_from_name(path: str, fallback: str) -> str:
    m = DATE_RE.search(Path(path).name)
    return m.group(1) if m else fallback


def parse_files_field(v: str) -> list:
    if not v:
        return []
    return [p.strip().strip('"') for p in v.split(";") if p.strip()]


def run_one(proj, menu, league, date, source, composites, out_dir, log_print):
    ensure_dir(Path(out_dir))
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    p_base, m_base = Path(proj).stem, Path(menu).stem
    board = str(Path(out_dir) / f"board_{league}_{date}_{p_base}__{m_base}_{ts}.csv")
    summary = str(Path(out_dir) / f"summary_{league}_{date}_{p_base}__{m_base}_{ts}.csv")
    cmd = [
        PY,
        ENGINE,
        "evaluate",
        "--league",
        league,
        "--projections",
        proj,
        "--menu",
        menu,
        "--composites",
        composites,
        "--agg",
        "mean",
        "--preview",
        "30",
        "--export",
        board,
        "--summary-out",
        summary,
        "--summary-top",
        "30",
        "--date",
        date,
        "--source",
        source,
        "--verbose",
    ]
    log_print(f"\n▶ Running: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in proc.stdout:
        log_print(line.rstrip())
    code = proc.wait()
    if code == 0:
        log_print(f"✅ Board → {board}")
        if Path(summary).exists():
            log_print(f"✅ Summary → {summary}")
        else:
            try:
                import pandas as pd

                df = pd.read_csv(board)
                if not df.empty and "Edge" in df.columns:
                    df["__abs_edge__"] = df["Edge"].astype(float).abs()
                    df = df.sort_values("__abs_edge__", ascending=False).head(30)
                    df.drop(columns=["__abs_edge__"], inplace=True, errors="ignore")
                df.to_csv(summary, index=False)
                log_print(f"⚠️ Engine skipped summary; wrote fallback → {summary}")
            except Exception as e:
                log_print(f"⚠️ Could not create fallback summary: {e}")
    else:
        log_print(f"❌ Engine exited with code {code}")


left = [
    [
        sg.Text("League"),
        sg.Combo(["cfb", "nfl"], DEF["league"], key="league", readonly=True, size=(8, 1)),
        sg.Text("Default Date"),
        sg.Input(DEF["date"], key="date", size=(12, 1)),
        sg.Text("Source"),
        sg.Input(DEF["source"], key="source", size=(15, 1)),
    ],
    [
        sg.Text("Projections CSVs (multi)"),
        sg.Input(key="projs", enable_events=True, size=(60, 1)),
        sg.FilesBrowse("Browse", file_types=(("CSV", "*.csv"),)),
    ],
    [
        sg.Text("Menus (CSV/JSON, multi)"),
        sg.Input(key="menus", enable_events=True, size=(60, 1)),
        sg.FilesBrowse("Browse", file_types=(("CSV/JSON", "*.csv;*.json"),)),
    ],
    [
        sg.Text("Composites JSON"),
        sg.Input(DEF["composites"], key="composites", size=(60, 1)),
        sg.FileBrowse("Browse", file_types=(("JSON", "*.json"),)),
    ],
    [
        sg.Text("Out Folder"),
        sg.Input(DEF["out_dir"], key="out_dir", size=(60, 1)),
        sg.FolderBrowse("Browse"),
    ],
    [sg.HorizontalSeparator()],
    [
        sg.Radio("Pair by index (N pairs)", "PAIR", True, key="pair_index"),
        sg.Radio("Cartesian product (N×M runs)", "PAIR", key="pair_cart"),
    ],
    [
        sg.Button("Run Batch", key="run", bind_return_key=True),
        sg.Button("Open Out Folder", key="open_out"),
    ],
]

right = [
    [
        sg.Multiline(
            size=(100, 25),
            key="log",
            autoscroll=True,
            reroute_stdout=True,
            reroute_stderr=True,
            write_only=True,
        )
    ]
]
layout = [[sg.Column(left), sg.VSeparator(), sg.Column(right)]]

if not Path(ENGINE).exists():
    sg.popup_error(
        f"engine.py not found at {ENGINE}. Place this GUI in the same folder as engine.py."
    )

win = sg.Window("Pick6 Runner – Batch", layout, finalize=True)


def log_print(msg: str):
    try:
        win["log"].print(msg)
    except Exception:
        print(msg)


while True:
    ev, vals = win.read()
    if ev in (sg.WIN_CLOSED, "Exit"):
        break
    if ev == "open_out":
        try:
            p = Path(vals.get("out_dir") or DEF["out_dir"])
            ensure_dir(p)
            os.startfile(str(p))
        except Exception as e:
            log_print(f"Could not open folder: {e}")
    if ev == "run":
        league = vals["league"].strip()
        default_date = vals["date"].strip()
        source = vals["source"].strip()
        composites = vals["composites"].strip()
        out_dir = vals["out_dir"].strip() or DEF["out_dir"]
        projs = parse_files_field(vals.get("projs", ""))
        menus = parse_files_field(vals.get("menus", ""))
        if not projs:
            log_print("❗ Select at least one projections CSV.")
            continue
        if not menus:
            log_print("❗ Select at least one menu file (CSV/JSON).")
            continue
        if vals.get("pair_cart"):
            pairs = [(p, m) for p in projs for m in menus]
        else:
            if len(projs) != len(menus):
                log_print(
                    "❗ 'Pair by index' requires equal counts. Use 'Cartesian product' instead."
                )
                continue
            pairs = list(zip(projs, menus, strict=False))
        log_print(f"Starting batch: {len(pairs)} run(s)")
        for i, (proj, menu) in enumerate(pairs, 1):
            date = guess_date_from_name(menu, guess_date_from_name(proj, default_date))
            log_print(
                f"\n[{i}/{len(pairs)}] league={league} date={date}\n  proj={proj}\n  menu={menu}"
            )
            try:
                run_one(proj, menu, league, date, source, composites, out_dir, log_print)
            except Exception as e:
                log_print(f"❌ Run failed: {e}")
win.close()
