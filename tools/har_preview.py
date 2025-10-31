import json
from pathlib import Path

from tools.har_utils import extract_offers_blob_from_har

HAR = Path(r".\inbox\pick6.draftkings.com.har")  # change if needed
OUT_DIR = Path("out")
OUT_DIR.mkdir(exist_ok=True)

# 1) load HAR + extract offers blob
har = json.loads(HAR.read_text(encoding="utf-8-sig"))
blob = extract_offers_blob_from_har(har)

# 2) collect likely market/label nodes
HINT_KEYS = {
    "marketName",
    "market",
    "market_title",
    "categoryName",
    "category",
    "subCategory",
    "title",
    "label",
    "name",
    "stat",
    "statType",
    "selectionName",
    "outcomeName",
}
examples = []


def walk(o, path=""):
    if isinstance(o, dict):
        keys = set(o.keys())
        if HINT_KEYS & keys:
            # thin the dict for display
            snap = {k: o[k] for k in sorted(keys & HINT_KEYS)}
            examples.append({"path": path, "snapshot": snap})
        for k, v in o.items():
            walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o[:200]):  # cap for speed
            walk(v, f"{path}[{i}]")


walk(blob)


# 3) write samples + all short strings for backup
def collect_strings(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            collect_strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_strings(v, out)
    elif isinstance(obj, str) and 1 <= len(obj) <= 100:
        out.add(obj)


labels = set()
collect_strings(blob, labels)

(OUT_DIR / "pick6_samples.json").write_text(json.dumps(examples[:200], indent=2), encoding="utf-8")
(OUT_DIR / "pick6_detected_labels.json").write_text(
    json.dumps(sorted(labels), indent=2), encoding="utf-8"
)
print(
    f"Wrote: out/pick6_samples.json (samples={len(examples)}) and out/pick6_detected_labels.json (labels={len(labels)})"
)
