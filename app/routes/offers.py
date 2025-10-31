from fastapi import APIRouter, Query
import os, sqlite3, math

router = APIRouter()

SIGMA = {
    "nfl": {"pass_yds":45, "rush_yds":18, "rec_yds":22},
    "cfb": {"pass_yds":52, "rush_yds":21, "rec_yds":25},
}
SQRT2 = 2.0 ** 0.5
def phi_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / SQRT2))

def _connect():
    path = os.environ.get("DB_PATH", os.path.join(os.getcwd(), "data", "pick6.db"))
    con = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con

SELECT_JOIN = """
SELECT p6.league, p6.player_name, p6.stat_name, p6.team, p6.opponent,
       p6.threshold, pr.projection, p6.prop, p6.last_updated
FROM pick6_rows p6
LEFT JOIN projections pr
  ON pr.league = p6.league
 AND pr.player_name = p6.player_name
 AND pr.stat_name = p6.stat_name
 AND pr.model = ?
WHERE p6.league = ?
ORDER BY p6.last_updated DESC
LIMIT ? OFFSET ?
"""

@router.get("/offers/with_projections")
def offers_with_projections(
    league: str = Query(..., pattern="^(cfb|nfl)$"),
    model: str = Query("default"),
    limit: int = Query(500, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    min_edge: float = Query(3.0),
):
    rows = []
    with _connect() as con:
        cur = con.cursor()
        cur.execute(SELECT_JOIN, (model, league, limit, offset))
        for r in cur.fetchall():
            d = dict(r)
            proj = d.get("projection")
            if proj is None:
                continue
            edge = float(proj) - float(d["threshold"])
            if edge < min_edge:
                continue
            sigma = SIGMA[league][d["stat_name"]]
            prob_over = phi_cdf(edge / sigma)
            d["edge"] = edge
            d["edge_yards"] = edge   # alias for compatibility
            d["prob_over"] = prob_over
            rows.append(d)
    # sort by edge desc
    rows.sort(key=lambda x: x["edge"], reverse=True)
    return {"rows": rows}
