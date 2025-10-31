#!/usr/bin/env python3
"""
CFBD Health Check — verifies API key + basic endpoints.
Usage examples (PowerShell):
  python .\tools\\cfbd_health.py --year 2025
  python .\tools\\cfbd_health.py --year 2025 --date 2025-10-04
Exit codes:
  0 OK, 2 no key, 3 HTTP error, 4 parse error, 5 missing requests
"""

import argparse
import json
import os
import sys
from datetime import datetime

try:
    import requests
except ImportError:
    print("ERROR: requests not installed. In venv: pip install requests", file=sys.stderr)
    sys.exit(5)

DEF_BASE = "https://api.collegefootballdata.com"


def bail(msg, code):
    print(msg, file=sys.stderr)
    sys.exit(code)


def req(path, params=None, base=DEF_BASE, key=None, timeout=12):
    url = base.rstrip("/") + path
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    r = requests.get(url, headers=headers, params=params or {}, timeout=timeout)
    if not r.ok:
        bail(f"HTTP {r.status_code} for {url}: {r.text[:200]}", 3)
    try:
        return r.json()
    except Exception as e:
        bail(f"JSON parse error from {url}: {e}", 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=datetime.utcnow().year)
    ap.add_argument("--date", default="", help="YYYY-MM-DD (optional slate check)")
    ap.add_argument("--base-url", default=DEF_BASE)
    ap.add_argument("--print", type=int, default=3, help="how many examples to print")
    args = ap.parse_args()

    key = os.getenv("CFBD_API_KEY", "").strip()
    if not key:
        bail("CFBD_API_KEY not set in environment.", 2)

    # Teams check
    teams = req("/teams/fbs", {"year": args.year}, base=args.base_url, key=key)
    print(f"CFBD OK — teams {args.year}: {len(teams)}")

    # Optional date check
    if args.date:
        params = {
            "year": args.year,
            "seasonType": "regular",
            "startDate": args.date,
            "endDate": args.date,
        }
        games = req("/games", params, base=args.base_url, key=key)
        print(f"Slate {args.date}: {len(games)} game(s)")
        for g in games[: args._get_kwargs() and args.__dict__.get("print", 3)]:
            h = g.get("home_team", "?")
            a = g.get("away_team", "?")
            s = g.get("start_date", "?")
            print(f"  - {a} @ {h}  {s}")

    # Machine‑readable summary (for GUIs/logs)
    out = {"year": args.year, "date": args.date or None, "teams_count": len(teams), "ok": True}
    print(json.dumps(out))
    sys.exit(0)


if __name__ == "__main__":
    main()
