from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Literal, Optional, List
from ..services.copula import p_all_hit

router = APIRouter()

SIGMA = {
    "nfl": {"pass_yds":45, "rush_yds":18, "rec_yds":22},
    "cfb": {"pass_yds":52, "rush_yds":21, "rec_yds":25},
}
MGCM = {3: 6.0, 4: None, 5: None, 6: 20.0}

class EVItem(BaseModel):
    player_name: str
    stat_name: Literal["pass_yds","rush_yds","rec_yds"]
    threshold: float
    projection: float
    sigma: Optional[float] = None
    team: Optional[str] = None
    opponent: Optional[str] = None

class EVPreviewReq(BaseModel):
    league: Literal["nfl","cfb"]
    k: Literal[3,4,5,6]
    stake: float = 1.0
    items: List[EVItem]

@router.post("/ev/preview")
async def ev_preview(req: EVPreviewReq):
    if req.k != len(req.items):
        raise HTTPException(400, detail="k must equal len(items)")
    items = []
    for it in req.items:
        sigma = it.sigma or SIGMA[req.league][it.stat_name]
        items.append({
            "projection": it.projection,
            "threshold": it.threshold,
            "sigma": sigma,
            "team": it.team,
            "opponent": it.opponent,
            "stat_name": it.stat_name,
        })
    p_all = p_all_hit(items)
    mgcm = MGCM.get(req.k)
    ev_floor = (req.stake * mgcm * p_all) if mgcm else None
    return {"k": req.k, "p_all_hit": p_all, "mgcm": mgcm, "ev_floor": ev_floor}
