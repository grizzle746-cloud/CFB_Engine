from math import isfinite
from typing import Any, Dict, List, Tuple

# Default priors (you can override via /brains/config.corr.priors)
_DEFAULT_PRIORS = {
    "same_team": {
        ("pass_yds", "pass_yds"): 0.22,
        ("pass_yds", "rec_yds"): 0.18,
        ("rec_yds", "rec_yds"): 0.12,
        ("rush_yds", "rush_yds"): 0.10,
        # ("rush_yds","pass_yds"): -0.08,  # ignored if mode=positive_only
    },
    "same_opponent": {
        ("pass_yds", "pass_yds"): 0.08,
        ("rec_yds", "rec_yds"): 0.06,
        ("rush_yds", "rush_yds"): 0.05,
    },
}


def _canon_pair(a: str, b: str) -> Tuple[str, str]:
    # symmetric key, order-independent
    return (a, b) if a <= b else (b, a)


def _get_prior(
    priors: Dict[str, Dict[Tuple[str, str], float]], ctx: str, s1: str, s2: str
) -> float:
    s1 = (s1 or "").strip().lower()
    s2 = (s2 or "").strip().lower()
    mp = priors.get(ctx, {})
    key = _canon_pair(s1, s2)
    return float(mp.get(key, 0.0))


def build_rho_matrix(items: List[Dict[str, Any]], corr_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    items: [{player_name, team, opponent, stat_name, ...}, ...]
    corr_cfg fields used:
      - mode: "positive_only" | "all"
      - rho_cap: float (e.g., 0.35)
      - shrink: float in [0,1], multiplies priors (e.g., 0.15)
      - priors: optional override dict matching _DEFAULT_PRIORS shape
      - max_from_team: int (not used here; your picker enforces it elsewhere)
    returns: { "rho": NxN list of lists, "summary": {"max":x,"mean":y} }
    """
    n = len(items)
    rho_cap = float(corr_cfg.get("rho_cap", 0.35))
    shrink = float(corr_cfg.get("shrink", 0.15))
    mode = str(corr_cfg.get("mode", "positive_only")).strip().lower()
    priors = corr_cfg.get("priors") or _DEFAULT_PRIORS

    # init
    rho = [[0.0] * n for _ in range(n)]
    # fill upper triangle
    for i in range(n):
        rho[i][i] = 1.0
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            s1, s2 = a.get("stat_name", ""), b.get("stat_name", "")
            t1, t2 = (a.get("team", "") or "").upper(), (b.get("team", "") or "").upper()
            o1, o2 = (a.get("opponent", "") or "").upper(), (b.get("opponent", "") or "").upper()

            base = 0.0
            if t1 and t2 and t1 == t2:
                base = max(base, _get_prior(priors, "same_team", s1, s2))
            if o1 and o2 and o1 == o2:
                base = max(base, _get_prior(priors, "same_opponent", s1, s2))

            r = shrink * base
            # cap and mode filter
            if r > rho_cap:
                r = rho_cap
            if mode == "positive_only" and r < 0.0:
                r = 0.0

            rho[i][j] = rho[j][i] = float(r)

    # summary
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            x = rho[i][j]
            if isfinite(x):
                vals.append(x)
    summary = {
        "max": (max(vals) if vals else 0.0),
        "mean": (sum(vals) / len(vals) if vals else 0.0),
    }
    return {"rho": rho, "summary": summary}
