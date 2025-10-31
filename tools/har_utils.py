from __future__ import annotations

import base64
import gzip
import io
import json
from collections.abc import Iterable

CANDIDATE_HINTS = ("pick6", "offers", "markets", "props")


def _decode_content(content: dict) -> bytes:
    text = content.get("text") or ""
    if not text:
        return b""
    data = text.encode("utf-8")
    if content.get("encoding") == "base64":
        data = base64.b64decode(text)
    if data[:2] == b"\x1f\x8b":  # gzip
        data = gzip.GzipFile(fileobj=io.BytesIO(data)).read()
    return data


def extract_offers_blob_from_har(har: dict) -> dict:
    """Return the first JSON response in HAR that looks like Pick6 offers/markets."""
    entries: Iterable[dict] = (har.get("log") or {}).get("entries") or []
    # Prefer URLs that look like pick6/offers/markets/props
    for e in entries:
        url = ((e.get("request") or {}).get("url") or "").lower()
        if not any(h in url for h in CANDIDATE_HINTS):
            continue
        content = (e.get("response") or {}).get("content") or {}
        raw = _decode_content(content)
        try:
            return json.loads(raw.decode("utf-8", errors="ignore"))
        except Exception:
            continue
    # Fallback: first JSON-ish entry
    for e in entries:
        content = (e.get("response") or {}).get("content") or {}
        raw = _decode_content(content)
        try:
            return json.loads(raw.decode("utf-8", errors="ignore"))
        except Exception:
            continue
    raise ValueError("No suitable JSON found in HAR.")
