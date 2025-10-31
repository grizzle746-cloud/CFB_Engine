# tools/preflight.py
import argparse
import csv
import json
import pathlib
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

# --- Base alias map (must be UPPERCASE) ---
BASE_ALIASES: dict[str, str] = {
    # SEC / BIG brands
    "BAMA": "BAMA",
    "ALA": "BAMA",
    "ALABAMA": "BAMA",
    "UGA": "UGA",
    "GEORGIA": "UGA",
    "UF": "UF",
    "FLA": "UF",
    "FLORIDA": "UF",
    "A&M": "A&M",
    "TA&M": "A&M",
    "TXAM": "A&M",
    "TEXAS A&M": "A&M",
    "LSU": "LSU",
    "ARK": "ARK",
    "ARKANSAS": "ARK",
    "MSST": "MSST",
    "MISS ST": "MSST",
    "MISSISSIPPI STATE": "MSST",
    "MISS": "MISS",
    "MISSISSIPPI": "MISS",
    "OLE MISS": "MISS",
    "TENN": "TENN",
    "TENNESSEE": "TENN",
    "MIZZ": "MIZZ",
    "MISSOURI": "MIZZ",
    "SCAR": "SCAR",
    "S CAR": "SCAR",
    "SOUTH CAROLINA": "SCAR",
    # Big Ten
    "OHIOST": "OHIOST",
    "OHIO ST": "OHIOST",
    "OH ST": "OHIOST",
    "OSU": "OHIOST",
    "MICH": "MICH",
    "MICHIGAN": "MICH",
    "MSU": "MSU",
    "MICH ST": "MSU",
    "MICHIGAN STATE": "MSU",
    "PSU": "PSU",
    "PENN ST": "PSU",
    "WISC": "WISC",
    "WISCONSIN": "WISC",
    "ILL": "ILL",
    "IL": "ILL",
    "ILLINOIS": "ILL",
    "IND": "IND",
    "INDIANA": "IND",
    "IOWA": "IOWA",
    "MINN": "MINN",
    "MINNESOTA": "MINN",
    "NEB": "NEB",
    "NEBRASKA": "NEB",
    "NW": "NW",
    "NWEST": "NW",
    "NORTHWESTERN": "NW",
    "RUT": "RUT",
    "RUTGERS": "RUT",
    # West Coast
    "ORE": "ORE",
    "OREG": "ORE",
    "OREGON": "ORE",
    "OREGST": "OREGST",
    "ORST": "OREGST",
    "OREGON STATE": "OREGST",
    "UW": "UW",
    "WASH": "UW",
    "WASHINGTON": "UW",
    "WASHST": "WASHST",
    "WSU": "WASHST",
    "WASH ST": "WASHST",
    "WASHINGTON STATE": "WASHST",
    "USC": "USC",
    "UCLA": "UCLA",
    "STAN": "STAN",
    "STNFRD": "STAN",
    "STANFORD": "STAN",
    "CAL": "CAL",
    # Big 12 (incl. newcomers)
    "TEX": "TEX",
    "TEXAS": "TEX",
    "OU": "OU",
    "OKLA": "OU",
    "OKLAHOMA": "OU",
    "OKST": "OKST",
    "OKLAST": "OKST",
    "OKLAHOMA STATE": "OKST",
    "KU": "KU",
    "KANSAS": "KU",
    "KSU": "KSU",
    "KSTATE": "KSU",
    "TCU": "TCU",
    "TTU": "TTU",
    "TXTECH": "TTU",
    "TEXAS TECH": "TTU",
    "BYU": "BYU",
    "HOU": "HOU",
    "HOUSTON": "HOU",
    "CINCY": "CIN",
    "CINCINNATI": "CIN",
    "CIN": "CIN",
    "UCF": "UCF",
    "WVU": "WVU",
    "WV": "WVU",
    "W VIRGINIA": "WVU",
    # ACC (+ ND)
    "FSU": "FSU",
    "CLEM": "CLEM",
    "CLEMSON": "CLEM",
    "UNC": "UNC",
    "NCST": "NCST",
    "NC ST": "NCST",
    "DUKE": "DUKE",
    "MIA": "MIA",
    "MIAMI": "MIA",
    "WAKE": "WAKE",
    "LOU": "LOU",
    "PITT": "PITT",
    "VT": "VT",
    "VATECH": "VT",
    "UVA": "UVA",
    "VIRGINIA": "UVA",
    "ND": "ND",
    "NOTRE DAME": "ND",
    # G5 & indies (high-freq)
    "APP": "APP",
    "APLST": "APP",
    "APP ST": "APP",
    "AF": "AF",
    "AIR FORCE": "AF",
    "ARST": "ARST",
    "ARK ST": "ARST",
    "BALL": "BALL",
    "BALLST": "BALL",
    "BALL ST": "BALL",
    "BGSU": "BGSU",
    "BGREEN": "BGSU",
    "BOISE": "BSU",
    "BSU": "BSU",
    "BOISE ST": "BSU",
    "BUF": "BUF",
    "BUFFALO": "BUF",
    "CCU": "CCU",
    "CSTCAR": "CCU",
    "COASTAL": "CCU",
    "CLT": "CLT",
    "CHAR": "CLT",
    "CHARLO": "CLT",
    "CHARLOTTE": "CLT",
    "CMU": "CMU",
    "CENT MICH": "CMU",
    "CSU": "CSU",
    "COLOST": "CSU",
    "COLORADO ST": "CSU",
    "ECU": "ECU",
    "EMU": "EMU",
    "EMICH": "EMU",
    "FAU": "FAU",
    "FIU": "FIU",
    "FRES": "FRES",
    "FRESNO": "FRES",
    "GAST": "GAST",
    "GA ST": "GAST",
    "GASO": "GASO",
    "GA SO": "GASO",
    "HAW": "HAW",
    "HAWAII": "HAW",
    "JMU": "JMU",
    "JMAD": "JMU",
    "KENT": "KENT",
    "KENTST": "KENT",
    "LIB": "LIB",
    "LT": "LT",
    "LA TECH": "LT",
    "MARSH": "MARSH",
    "MRSHL": "MARSH",
    "MEM": "MEM",
    "MIOH": "MIOH",
    "MIAOH": "MIOH",
    "MTSU": "MTSU",
    "NAVY": "NAVY",
    "NEV": "NEV",
    "NEVADA": "NEV",
    "NIU": "NIU",
    "NILL": "NIU",
    "NMSU": "NMSU",
    "UNM": "UNM",
    "NMEX": "UNM",
    "UNLV": "UNLV",
    "UNT": "UNT",
    "NTEXAS": "UNT",
    "USA": "USA",
    "USF": "USF",
    "SFLA": "USF",
    "USM": "USM",
    "USU": "USU",
    "UTAHST": "USU",
    "UTEP": "UTEP",
    "UTSA": "UTSA",
    "TXSA": "UTSA",
    "UAB": "UAB",
    "UCONN": "UCONN",
    "UMASS": "UMASS",
    "TOL": "TOL",
    "TROY": "TROY",
    "SDSU": "SDSU",
    "SDGST": "SDSU",
    "SJSU": "SJSU",
    "SJST": "SJSU",
    "TXST": "TXST",
    "TXSTSM": "TXST",
    "WKU": "WKU",
    "WMU": "WMU",
    "WMICH": "WMU",
    "WYO": "WYO",
}

# --- Extra aliases (values are canon codes) ---
P6_EXTRA_ALIASES: dict[str, str] = {
    "IU": "IND",
    "IND": "IND",
    "RU": "RUT",
    "UMD": "MD",
    "UTAH": "UTAH",
    "ASU": "ASU",
    "AUBURN": "AUB",
    "BC": "BC",
    "GT": "GT",
    "GATECH": "GT",
    "ODU": "ODU",
    "TEMPLE": "TEMPLE",
    "RICE": "RICE",
    "UL": "LOU",
    "LOU": "LOU",
    "AKRON": "AKRON",
    "IOWAST": "ISU",
    "ISU": "ISU",
    "COLO": "COLO",
    "SC": "SCAR",
    "SCAR": "SCAR",
    "TOLEDO": "TOLEDO",
    "ARIZ": "ARIZ",
    "SMU": "SMU",
}
EXTRA_ALIASES: dict[str, str] = {
    "IU": "IND",
    "RU": "RUT",
    "UMD": "MD",
    "SC": "SCAR",
    "UL": "LOU",
    "IOWAST": "ISU",
    "AUBURN": "AUB",
    "MIZZOU": "MIZZ",
    "GATECH": "GT",
    "TA&M": "A&M",
    "TAMU": "TAMU",
    "AUB": "AUB",
    "SMU": "SMU",
    "GT": "GT",
    "UTAH": "UTAH",
    "ASU": "ASU",
    "ODU": "ODU",
    "TEMPLE": "TEMPLE",
    "RICE": "RICE",
    "AKRON": "AKRON",
    "ARIZ": "ARIZ",
    "COLO": "COLO",
    "ISU": "ISU",
    "SCAR": "SCAR",
    "LOU": "LOU",
    "MD": "MD",
    "BC": "BC",
    "ARMY": "ARMY",
    "PURDUE": "PURDUE",
}

POWER5: set[str] = {
    "BAMA",
    "UGA",
    "UF",
    "A&M",
    "LSU",
    "ARK",
    "MSST",
    "MISS",
    "TENN",
    "MIZZ",
    "SCAR",
    "OHIOST",
    "MICH",
    "MSU",
    "PSU",
    "WISC",
    "ILL",
    "IND",
    "IOWA",
    "MINN",
    "NEB",
    "NW",
    "RUT",
    "USC",
    "UCLA",
    "ORE",
    "OREGST",
    "UW",
    "CAL",
    "STAN",
    "TEX",
    "OU",
    "OKST",
    "KU",
    "KSU",
    "TCU",
    "TTU",
    "BYU",
    "HOU",
    "CIN",
    "UCF",
    "WVU",
    "FSU",
    "CLEM",
    "UNC",
    "NCST",
    "DUKE",
    "MIA",
    "WAKE",
    "LOU",
    "PITT",
    "VT",
    "UVA",
    "ND",
}
G5: set[str] = {
    "APP",
    "AF",
    "ARST",
    "BALL",
    "BGSU",
    "BSU",
    "BUF",
    "CCU",
    "CLT",
    "CMU",
    "CSU",
    "ECU",
    "EMU",
    "FAU",
    "FIU",
    "FRES",
    "GAST",
    "GASO",
    "HAW",
    "JMU",
    "KENT",
    "LIB",
    "LT",
    "MARSH",
    "MEM",
    "MIOH",
    "MTSU",
    "NAVY",
    "NEV",
    "NIU",
    "NMSU",
    "UNM",
    "UNLV",
    "UNT",
    "USA",
    "USF",
    "USM",
    "USU",
    "UTEP",
    "UTSA",
    "UAB",
    "UCONN",
    "UMASS",
    "TOL",
    "TROY",
    "SDSU",
    "SJSU",
    "TXST",
    "WKU",
    "WMU",
    "WYO",
}

# Canon map & codes
CANON_MAP: dict[str, str] = {}
CANON_MAP.update(BASE_ALIASES)
CANON_MAP.update(P6_EXTRA_ALIASES)
CANON_MAP.update(EXTRA_ALIASES)
CANON_CODES: set[str] = set(CANON_MAP.values()) | set(POWER5) | set(G5)

STAT_ALIAS: dict[str, str] = {
    "passing yards": "pass_yds",
    "pass yds": "pass_yds",
    "pass_yds": "pass_yds",
    "rushing yards": "rush_yds",
    "rush yds": "rush_yds",
    "rush_yds": "rush_yds",
    "receiving yards": "rec_yds",
    "rec yds": "rec_yds",
    "rec_yds": "rec_yds",
}


# --- Normalizers ---
def norm_lower(s: Any) -> str:
    return (str(s) if s is not None else "").strip().lower()


def norm_team(x: Any) -> str:
    s = (str(x) if x is not None else "").strip().upper()
    if not s:
        return ""
    return CANON_MAP.get(s, s)


def norm_stat(s: Any) -> str:
    k = (str(s) if s is not None else "").strip().lower()
    return STAT_ALIAS.get(k, k)


# --- Loaders ---
def load_projections_csv(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({(k or "").lower(): v for k, v in row.items()})
    return rows


def load_menu_json(path: str) -> list[dict[str, Any]]:
    raw = pathlib.Path(path).read_text(encoding="utf-8")
    try:
        js = json.loads(raw)
    except Exception as e:
        sys.exit(f"ERROR: menu not valid JSON: {e}")

    if isinstance(js, list):
        arr = js
    elif isinstance(js, dict):
        arr = list(js.values()) if all(isinstance(v, dict) for v in js.values()) else [js]
    else:
        arr = []

    out: list[dict[str, Any]] = []
    for row in arr:
        if isinstance(row, dict):
            out.append({(k or "").lower(): v for k, v in row.items()})
    return out


# --- Keys & indexes ---
def key_row(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        norm_lower(row.get("player_name") or row.get("player")),
        norm_team(row.get("team")),
        norm_team(row.get("opponent")),
        norm_stat(row.get("stat_name") or row.get("stat")),
    )


def build_proj_pair_counts_by_player(rows: Iterable[dict[str, Any]]) -> dict[str, Counter]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        p, t, o, _s = key_row(r)
        if p and t and o:
            counts[p][(t, o)] += 1
    return counts


def guess_player_team_with_confidence(
    rows: Iterable[dict[str, Any]],
) -> dict[str, tuple[str, float, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        p = norm_lower(r.get("player_name") or r.get("player"))
        t = norm_team(r.get("team"))
        if p and t:
            counts[p][t] += 1
    out: dict[str, tuple[str, float, int]] = {}
    for p, ctr in counts.items():
        team, c = ctr.most_common(1)[0]
        total = sum(ctr.values())
        share = (c / total) if total else 0.0
        out[p] = (team, share, total)
    return out


# --- Flip detection ---
def detect_flips_naive(
    proj_rows: list[dict[str, Any]], menu_rows: list[dict[str, Any]]
) -> set[tuple[str, str, str, str]]:
    flips: set[tuple[str, str, str, str]] = set()
    idx: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for r in proj_rows:
        p, t, o, s = key_row(r)
        if p and s:
            idx[(p, s)].add((t, o))
    for r in menu_rows:
        p, t, o, s = key_row(r)
        if p and s and (o, t) in idx[(p, s)]:
            disp = (r.get("player_name") or r.get("player") or "").strip()
            flips.add((p, disp, t, o))
    return flips


def detect_flips_roster(
    proj_rows: list[dict[str, Any]],
    menu_rows: list[dict[str, Any]],
    min_support: int = 2,
    min_team_share: float = 0.6,
) -> set[tuple[str, str, str, str]]:
    flips: set[tuple[str, str, str, str]] = set()
    roster = guess_player_team_with_confidence(proj_rows)
    pair_counts = build_proj_pair_counts_by_player(proj_rows)
    menu_team_by_player: dict[str, set[str]] = defaultdict(set)
    for r in menu_rows:
        p = norm_lower(r.get("player_name") or r.get("player"))
        t = norm_team(r.get("team"))
        if p and t:
            menu_team_by_player[p].add(t)

    for r in menu_rows:
        p, t, o, s = key_row(r)
        if not p or not s:
            continue
        guess_team, share, _total = roster.get(p, ("", 0.0, 0))
        if not guess_team:
            continue
        if o != guess_team or t == guess_team:
            continue
        support = pair_counts.get(p, Counter()).get((guess_team, t), 0)
        ambiguous = pair_counts.get(p, Counter()).get((t, guess_team), 0) > 0
        menu_mixed = guess_team in menu_team_by_player.get(p, set())
        if support >= min_support and share >= min_team_share and not ambiguous and not menu_mixed:
            disp = (r.get("player_name") or r.get("player") or "").strip()
            flips.add((p, disp, t, o))
    return flips


# --- Filters ---
def filter_scope(rows: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    if scope == "all":
        return rows
    keep: set[str] = POWER5 if scope == "power5" else G5
    out: list[dict[str, Any]] = []
    for r in rows:
        t = norm_team(r.get("team"))
        o = norm_team(r.get("opponent"))
        if t in keep or o in keep:
            out.append(r)
    return out


def build_known_teams(
    proj_rows: Iterable[dict[str, Any]], menu_rows: Iterable[dict[str, Any]]
) -> set[str]:
    known: set[str] = set(CANON_CODES)
    for r in proj_rows:
        known.add(norm_team(r.get("team")))
        known.add(norm_team(r.get("opponent")))
    for r in menu_rows:
        known.add(norm_team(r.get("team")))
        known.add(norm_team(r.get("opponent")))
    return known


# --- Issue export & auto-fix ---
def emit_issues_csv(rows: list[dict[str, str]], path: str) -> None:
    fieldnames = ["type", "label", "player", "team", "opponent", "stat", "message", "meta"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def auto_fix_flips(
    menu_rows: list[dict[str, Any]], flip_set: set[tuple[str, str, str, str]]
) -> tuple[list[dict[str, Any]], int]:
    flip_keys: set[tuple[str, str, str]] = {(pkey, t, o) for (pkey, _disp, t, o) in flip_set}
    fixed = 0
    out: list[dict[str, Any]] = []
    for r in menu_rows:
        row = dict(r)
        pkey = norm_lower(row.get("player_name") or row.get("player"))
        tnorm = norm_team(row.get("team"))
        onorm = norm_team(row.get("opponent"))
        if (pkey, tnorm, onorm) in flip_keys:
            # why: swap confidently detected flips
            raw_t = row.get("team")
            row["team"] = row.get("opponent")
            row["opponent"] = raw_t
            fixed += 1
        out.append(row)
    return out, fixed


# --- Pretty table for only-flips ---
def _render_table(rows: list[list[str]], headers: list[str]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, v in enumerate(r):
            widths[i] = max(widths[i], len(str(v)))

    def fmt_row(vals: list[str]) -> str:
        return " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(vals))

    sep = "-+-".join("-" * w for w in widths)
    out = [fmt_row(headers), sep]
    out += [fmt_row(r) for r in rows]
    return "\n".join(out)


# --- Reporting ---
def print_flip_report(
    flip_set: set[tuple[str, str, str, str]],
    by: str,
    pair_counts: dict[str, Counter],
    roster: dict[str, tuple[str, float, int]],
) -> None:
    if not flip_set or by == "none":
        return
    print("\nFlip summary:")
    if by == "player":
        agg: dict[str, int] = defaultdict(int)
        for p, disp, _t, _o in flip_set:
            agg[f"{p} | {disp}"] += 1
        for k, n in sorted(agg.items(), key=lambda x: (-x[1], x[0])):
            pkey = k.split(" | ")[0]
            guess_team, share, total = roster.get(pkey, ("", 0.0, 0))
            print(f" - {k}: {n} flips (guess={guess_team}, share={share:.2f}, proj_rows={total})")
    elif by == "player_stat":
        for p, disp, t, o in sorted(flip_set):
            guess_team, share, total = roster.get(p, ("", 0.0, 0))
            support = pair_counts.get(p, Counter()).get((guess_team, t), 0)
            print(
                f" - {disp}: team={t}, opp={o}, guess={guess_team}, share={share:.2f}, support={support}, proj_rows={total}"
            )


# --- Main ---
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--projections", required=True)
    ap.add_argument("--menu", required=True)
    ap.add_argument("--warn-only", action="store_true")
    ap.add_argument("--scope", choices=["all", "power5", "g5"], default="all")
    ap.add_argument("--flip-heuristic", choices=["roster", "naive"], default="roster")
    ap.add_argument("--flip-min-support", type=int, default=2)
    ap.add_argument("--flip-min-team-share", type=float, default=0.6)
    ap.add_argument("--flip-report", choices=["none", "player", "player_stat"], default="none")
    ap.add_argument("--emit-issues", help="Write issues to CSV file")
    ap.add_argument(
        "--auto-fix-flips",
        metavar="OUT_JSON",
        help="Write a menu JSON with team/opp swapped for detected flips",
    )
    ap.add_argument(
        "--only-flips",
        action="store_true",
        help="Suppress other checks and print a clean flips table",
    )
    args = ap.parse_args()

    proj = load_projections_csv(args.projections)
    menu = load_menu_json(args.menu)

    proj = filter_scope(proj, args.scope)
    menu = filter_scope(menu, args.scope)

    for r in proj:
        r["stat_name"] = norm_stat(r.get("stat_name") or r.get("stat"))
    for r in menu:
        r["stat_name"] = norm_stat(r.get("stat_name") or r.get("stat"))

    pk_proj = {key_row(r) for r in proj}
    pk_menu = {key_row(r) for r in menu}
    inter = pk_proj & pk_menu

    print(f"PROJ rows: {len(proj):,}  |  MENU rows: {len(menu):,}")
    print(
        f"Join keys (player|team|opp|stat) — PROJ: {len(pk_proj):,}  MENU: {len(pk_menu):,}  INTERSECT: {len(inter):,}"
    )

    # Flip detection (with thresholds if roster)
    if args.flip_heuristic == "naive":
        flip_set = detect_flips_naive(proj, menu)
    else:
        flip_set = detect_flips_roster(
            proj, menu, min_support=args.flip_min_support, min_team_share=args.flip_min_team_share
        )

    # --- ONLY-FLIPS MODE ---
    if args.only_flips:
        roster = guess_player_team_with_confidence(proj)
        pair_counts = build_proj_pair_counts_by_player(proj)
        rows: list[list[str]] = []
        for pkey, display, t, o in sorted(flip_set):
            guess_team, share, total = roster.get(pkey, ("", 0.0, 0))
            support = pair_counts.get(pkey, Counter()).get((guess_team, t), 0)
            rows.append([display, t, o, guess_team, f"{share:.2f}", str(support), str(total)])
        if rows:
            table = _render_table(
                rows,
                headers=[
                    "Player",
                    "MenuTeam",
                    "MenuOpp",
                    "GuessTeam",
                    "Share",
                    "Support",
                    "ProjRows",
                ],
            )
            print("\nSuspected team/opponent flips:")
            print(table)
            print(f"\nTotal flips: {len(rows)}")
        else:
            print("\nNo suspected flips.")
        # Optional auto-fix still works in only-flips
        if args.auto_fix_flips:
            if flip_set:
                fixed_menu, n_fixed = auto_fix_flips(menu, flip_set)
                with open(args.auto_fix_flips, "w", encoding="utf-8") as f:
                    json.dump(fixed_menu, f, ensure_ascii=False, indent=2)
                print(
                    f"Auto-fix: swapped team/opponent on {n_fixed} menu rows → {args.auto_fix_flips}"
                )
            else:
                print("Auto-fix: no flips detected; nothing written.")
        if flip_set and not args.warn_only:
            sys.exit(1)
        return

    # --- Full checks path (legacy+enhanced) ---
    issues_lines: list[str] = []
    issues_rows: list[dict[str, str]] = []

    known = build_known_teams(proj, menu)

    def check_alias_side(rows: list[dict[str, Any]], label: str) -> None:
        for r in rows:
            t = norm_team(r.get("team"))
            o = norm_team(r.get("opponent"))
            nm = (r.get("player_name") or r.get("player") or "").strip()
            if t and (t not in CANON_CODES) and (t not in known):
                msg = f"[{label}] Unknown team alias: '{t}' for {nm}"
                issues_lines.append(msg)
                issues_rows.append(
                    {
                        "type": "unknown_team",
                        "label": label,
                        "player": nm,
                        "team": t,
                        "opponent": o or "",
                        "stat": "",
                        "message": msg,
                        "meta": "",
                    }
                )
            if o and (o not in CANON_CODES) and (o not in known):
                msg = f"[{label}] Unknown opponent alias: '{o}' for {nm}"
                issues_lines.append(msg)
                issues_rows.append(
                    {
                        "type": "unknown_opp",
                        "label": label,
                        "player": nm,
                        "team": t or "",
                        "opponent": o,
                        "stat": "",
                        "message": msg,
                        "meta": "",
                    }
                )

    check_alias_side(menu, "menu")
    check_alias_side(proj, "projections")

    roster = guess_player_team_with_confidence(proj)
    pair_counts = build_proj_pair_counts_by_player(proj)
    for pkey, display, t, o in sorted(flip_set):
        guess_team, share, total = roster.get(pkey, ("", 0.0, 0))
        support = pair_counts.get(pkey, Counter()).get((guess_team, t), 0)
        msg = f"[cross] Possible team/opponent flip for {display} (team={t}, opp={o})"
        meta = f"guess={guess_team}, share={share:.2f}, support={support}, proj_rows={total}"
        issues_lines.append(msg)
        issues_rows.append(
            {
                "type": "flip",
                "label": "cross",
                "player": display,
                "team": t,
                "opponent": o,
                "stat": "",
                "message": msg,
                "meta": meta,
            }
        )

    if issues_lines:
        print("Preflight found issues:")
        for line in issues_lines:
            print(" - " + line)
        print(f"\nTotal issues: {len(issues_lines)}")
        if args.emit_issues:
            emit_issues_csv(issues_rows, args.emit_issues)
            print(f"Issues written to: {args.emit_issues}")
    else:
        print("Preflight OK — projections & menu look aligned.")

    print_flip_report(flip_set, args.flip_report, pair_counts, roster)

    if args.auto_fix_flips:
        if flip_set:
            fixed_menu, n_fixed = auto_fix_flips(menu, flip_set)
            with open(args.auto_fix_flips, "w", encoding="utf-8") as f:
                json.dump(fixed_menu, f, ensure_ascii=False, indent=2)
            print(f"Auto-fix: swapped team/opponent on {n_fixed} menu rows → {args.auto_fix_flips}")
        else:
            print("Auto-fix: no flips detected; nothing written.")

    if issues_lines and not args.warn_only:
        sys.exit(1)


if __name__ == "__main__":
    main()
