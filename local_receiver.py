import json
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI()

# ---- CORS: allow Pick6 webapp to call localhost receiver
ALLOWED_ORIGINS = [
    "https://pick6.draftkings.com",
    "https://www.draftkings.com",
    "http://localhost",
    "http://127.0.0.1",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],  # includes content-type, x-league
)

INBOX = Path("inbox")
INBOX.mkdir(parents=True, exist_ok=True)


def ts():
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


# (Optional) explicit preflight handler; CORSMiddleware will normally handle this,
# but having it removes any ambiguity with proxies.
@app.options("/pick6")
async def options_pick6():
    return JSONResponse(status_code=204, content=None)


@app.post("/pick6")
async def pick6(request: Request, x_league: str | None = Header(default=None)):
    raw = await request.body()
    league = (x_league or "unknown").lower()
    name = f"pick6_offers_{league}_{ts()}.json"
    path = INBOX / name
    with open(path, "wb") as f:
        f.write(raw)
    try:
        _ = json.loads(raw.decode("utf-8", errors="ignore"))
        ok = True
    except Exception:
        ok = False
    return JSONResponse({"saved": str(path), "bytes": len(raw), "json_ok": ok})


# --- add/imports (near the top with other imports) ---
from pathlib import Path

from fastapi.responses import PlainTextResponse

# --- ensure an INBOX path exists (put near where your FastAPI app is created) ---
INBOX = Path(__file__).with_name("inbox")
INBOX.mkdir(parents=True, exist_ok=True)


# --- add routes (anywhere after `app = FastAPI(...)`) ---
@app.get("/", response_class=PlainTextResponse)
async def root():
    return "Pick6 Receiver OK. POST JSON to /pick6"


@app.get("/health")
async def health():
    return {"ok": True, "inbox": str(INBOX.resolve())}
