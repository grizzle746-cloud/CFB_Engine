from __future__ import annotations

from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
INBOX = ROOT / "inbox"
INBOX.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Pick6 Local Receiver")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/pick6")
async def pick6(request: Request) -> dict:
    raw = await request.body()
    if not raw:
        raise HTTPException(400, "empty body")
    ts = datetime.utcnow().strftime("%Y-%m-%d_%H%M%S")
    path = INBOX / f"pick6_{ts}.json"
    path.write_bytes(raw)
    return {"ok": True, "path": str(path)}


@app.get("/")
def root() -> dict:
    return {"ok": True}


def main() -> None:
    uvicorn.run("tools.local_receiver:app", host="127.0.0.1", port=8787, reload=False)


if __name__ == "__main__":
    main()
