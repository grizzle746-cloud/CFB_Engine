from __future__ import annotations
import numpy as np

RHO_CAP = 0.35
SHRINK = 0.15
DRAWS = 3000

def _rho_prior(a: dict, b: dict) -> float:
    rho = 0.0
    # same-team pass<->rec positive prior
    if a.get("team") and b.get("team") and a["team"] == b["team"]:
        if {a["stat_name"], b["stat_name"]} == {"pass_yds", "rec_yds"}:
            rho = max(rho, 0.20)
    # opponents pass<->pass positive prior
    if (a.get("team") and b.get("opponent") and a["team"] == b["opponent"] and
        b.get("team") and a.get("opponent") and b["team"] == a["opponent"] and
        a["stat_name"] == b["stat_name"] == "pass_yds"):
        rho = max(rho, 0.15)
    return rho

def build_corr(items):
    n = len(items)
    R = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i+1, n):
            rho = _rho_prior(items[i], items[j])
            rho = max(0.0, min(RHO_CAP, rho)) * (1.0 - SHRINK)
            R[i, j] = R[j, i] = rho
    # SPD safeguard
    w, V = np.linalg.eigh(R)
    w[w < 1e-6] = 1e-6
    return (V * w) @ V.T

def p_all_hit(items):
    n = len(items)
    z = np.array([(it["projection"] - it["threshold"]) / it["sigma"] for it in items], dtype=float)
    R = build_corr(items)
    L = np.linalg.cholesky(R)
    Z = L @ np.random.normal(size=(n, DRAWS))
    hits = (Z.T > -z).all(axis=1).mean()
    return float(hits)
