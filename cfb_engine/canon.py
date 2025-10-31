import hashlib, json

VOLATILE_KEYS = {"timestamp", "ts", "createdAt", "updatedAt"}

def _strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: _strip_volatile(v) for k, v in sorted(obj.items()) if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [_strip_volatile(x) for x in obj]
    return obj

def canonicalize(raw_obj) -> str:
    clean = _strip_volatile(raw_obj)
    return json.dumps(clean, separators=(",", ":"), ensure_ascii=False)

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()