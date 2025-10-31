# tools/local_receiver.py
import json
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request

app = FastAPI()
INBOX = Path(__file__).resolve().parents[1] / "inbox"
INBOX.mkdir(parents=True, exist_ok=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


@app.post("/pick6")
async def pick6_endpoint(request: Request):
    raw = await request.body()
    if not raw:
        return {"ok": False, "reason": "empty body"}
    # Best-effort JSON validation (do not reformat)
    try:
        json.loads(raw.decode("utf-8", "ignore"))
    except Exception:
        pass  # still save for debugging
    league = (request.headers.get("X-League") or "cfb").lower()
    safe_league = "".join(c for c in league if c.isalnum() or c == "_")
    out = INBOX / f"pick6_offers_{safe_league}_{ts()}.json"
    out.write_bytes(raw)
    print(f"[pick6] saved -> {out} (bytes={len(raw)})")
    return {"ok": True, "path": str(out), "bytes": len(raw)}


if __name__ == "__main__":
    import uvicorn

    # IMPORTANT: run with the app object to avoid import-by-string issues
    uvicorn.run(app, host="127.0.0.1", port=8787, reload=False)
