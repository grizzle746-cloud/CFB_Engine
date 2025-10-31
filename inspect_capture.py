import json
import sys
from pathlib import Path

p = sys.argv[1]
js = json.loads(Path(p).read_text(encoding="utf-8", errors="ignore"))


def walk(x, path=()):
    if isinstance(x, dict):
        # market-like objects
        if any(k in x for k in ("targetValue", "line", "threshold")) and any(
            k in x for k in ("marketCategory", "category", "name")
        ):
            cat = x.get("marketCategory") or x.get("category") or x.get("name")
            line = x.get("targetValue", x.get("line", x.get("threshold")))
            # some captures carry names on market itself:
            cand_player = (
                x.get("participantName")
                or x.get("playerName")
                or x.get("athleteName")
                or x.get("displayName")
                or x.get("name")
            )
            print(
                f"[MARKET] cat={cat!r} line={line!r} player_hint={cand_player!r} path={'.'.join(path) or '/'}"
            )
        # obvious player blobs
        if "player" in x and isinstance(x["player"], dict):
            n = x["player"].get("displayName") or x["player"].get("name")
            t = x["player"].get("teamAbbreviation") or x["player"].get("team")
            print(f"[PLAYER] {n!r} team={t!r} path={'.'.join(path + ('player',))}")
        for k, v in x.items():
            walk(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x[:2000]):  # cap to avoid spam
            walk(v, path + (f"[{i}]",))


if __name__ == "__main__":
    walk(js)
