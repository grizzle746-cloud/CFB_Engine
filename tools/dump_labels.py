import json
import re
from collections import Counter

p = r".\inbox\pick6_offers.json"
with open(p, encoding="utf-8-sig") as f:
    d = json.load(f)

texts = []


def walk(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if (
                k
                and isinstance(k, str)
                and k.lower()
                in (
                    "label",
                    "marketname",
                    "stat",
                    "statname",
                    "name",
                    "displayname",
                    "category",
                    "title",
                    "subtitle",
                    "group",
                    "metric",
                    "display",
                    "fullLabel",
                    "offerLabel",
                )
            ):
                if isinstance(v, str):
                    texts.append(v)
            walk(v)
    elif isinstance(x, list):
        for it in x:
            walk(it)


walk(d)

norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
cand = [norm(s) for s in texts if s and len(s) < 100]

keywords = (
    "rec",
    "rush",
    "pass",
    "yd",
    "yard",
    "yards",
    "attempt",
    "completion",
    "td",
    "touchdown",
    "comp",
    "att",
    "receiving",
    "passing",
    "rushing",
)

keep = [s for s in cand if any(w in s for w in keywords)]

for s, n in Counter(keep).most_common(200):
    print(f"{n:4}  {s}")
