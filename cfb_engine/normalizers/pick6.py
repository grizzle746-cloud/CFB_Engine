from typing import Iterable, Dict, Any

ALLOWED = ("pass","rush","receiv")

def _market_allowed(label: str) -> bool:
    l = (label or "").lower()
    return any(k in l for k in ALLOWED)

def _market_to_stat(label: str) -> str:
    l = (label or "").lower()
    if "pass" in l: return "pass_yds"
    if "rush" in l: return "rush_yds"
    return "rec_yds"

# Path A: native Pick6 JSON (pickableMarkets / pickableEntities)
def flatten_pick6(obj: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    markets = obj.get("pickableMarkets") or []
    for m in markets:
        label = m.get("marketCategory") or m.get("marketName") or ""
        if not _market_allowed(label):
            continue
        stat_name = _market_to_stat(label)
        for ent in m.get("pickableEntities") or []:
            player = ent.get("playerName") or ent.get("name") or "Unknown"
            team = ent.get("teamAbbrev") or None
            opp = ent.get("opponentAbbrev") or None
            threshold = ent.get("targetLine") or ent.get("targetValue")
            offer_id = str(ent.get("id") or ent.get("entityId") or f"{player}:{label}:{threshold}")
            yield {
                "offer_id": offer_id,
                "market": label,
                "stat_name": stat_name,
                "player_name": player,
                "team": team,
                "opponent": opp,
                "threshold": float(threshold),
                "line_type": "more_less",
            }

# Path B: userscript DOM-fallback rows (array of dicts)
def from_dom_rows(rows: Iterable[Dict[str, Any]]) -> Iterable[Dict[str, Any]]:
    for r in rows:
        yield {
            "offer_id": f"{r['player_name']}:{r['prop']}:{r['threshold']}",
            "market": r["prop"],
            "stat_name": r["stat_name"],
            "player_name": r["player_name"],
            "team": r.get("team"),
            "opponent": r.get("opponent"),
            "threshold": float(r["threshold"]),
            "line_type": "more_less",
        }