# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Build the offline Wikidata snapshot used for linking (data/kb/wikidata_kb.jsonl).

Wikidata structured data is CC0 (https://www.wikidata.org/wiki/Wikidata:Licensing). Runs once, by hand;
the output is committed, so tests, evals and CI never touch the network. Polite: one batched request at a
time, a descriptive User-Agent, backoff on HTTP 429.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

LANGS = ["uk", "ru", "en", "it", "pl"]
HOME = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "entity-graph-demo/0.1 (offline KB snapshot builder)"}


def get(params: dict[str, str], tries: int = 6) -> dict:
    url = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 5) * (i + 1))
    raise RuntimeError("unreachable")


def main() -> int:
    seeds = json.loads((HOME / "data/kb/seeds.json").read_text(encoding="utf-8"))
    typed = {q: t for t, qs in seeds["entities"].items() for q in qs}
    ids = list(typed) + seeds["distractors"]
    rows = []
    for i in range(0, len(ids), 40):
        batch = ids[i : i + 40]
        data = get({"action": "wbgetentities", "ids": "|".join(batch), "props": "labels|aliases|descriptions",
                    "languages": "|".join(LANGS)})
        for q in batch:
            e = data["entities"][q]
            labels = {lg: e.get("labels", {}).get(lg, {}).get("value") for lg in LANGS}
            aliases = {lg: [a["value"] for a in e.get("aliases", {}).get(lg, [])][:8] for lg in LANGS}
            desc = e.get("descriptions", {}).get("en", {}).get("value", "")
            rows.append({"qid": q, "type": typed.get(q, seeds["distractor_types"].get(q)), "labels": labels, "aliases": aliases, "description_en": desc})
        time.sleep(2)
    out = HOME / "data/kb/wikidata_kb.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} items -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
