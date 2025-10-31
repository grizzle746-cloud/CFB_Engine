import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

API_KEY = os.getenv("API_KEY", "")  # set in shell for local testing


class Row(BaseModel):
    player_name: str
    pos: str | None = ""
    team: str
    opponent: str
    game: str
    game_date: str  # YYYY-MM-DD
    kickoff_et: str | None = ""
    stat_name: str
    projection: float = Field(..., ge=0)
    league: str = "nfl"
    source: str = "Sportsline"


app = FastAPI(title="Engine Ingest", version="1.0.0")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/v1/ingest/sportsline")
def ingest(rows: list[Row], authorization: str = Header(default="")):
    if not API_KEY:
        raise HTTPException(500, "Server not configured (API_KEY missing)")
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(401, "Unauthorized")
    return {"ok": True, "rows": len(rows)}
