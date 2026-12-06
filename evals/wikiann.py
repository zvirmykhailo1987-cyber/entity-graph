# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""NER F1 per language on a public corpus: WikiANN (Pan et al., 2017; Rahimi et al., 2019), test split.

The dataset card on Hugging Face declares ``license: unknown``, so its sentences are **not** redistributed
here: they are fetched into data/external/ (git-ignored) through the Hugging Face datasets-server JSON API,
the first N test sentences per language, and only the scores are committed. WikiANN has PER, ORG and LOC
only, so GLiNER is asked for those three labels.

    python evals/wikiann.py --n 200            # writes evals/results/wikiann.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME / "src"))

from entitygraph.corpus import write_json  # noqa: E402
from entitygraph.scoring import micro  # noqa: E402

LANGS = ["uk", "ru", "en", "it", "pl"]
TAGS = {1: "PER", 2: "PER", 3: "ORG", 4: "ORG", 5: "LOC", 6: "LOC"}
GLINER = {"person": "PER", "organization": "ORG", "location": "LOC"}
API = "https://datasets-server.huggingface.co/rows"


def fetch(lang: str, n: int) -> list[dict]:
    path = HOME / "data" / "external" / f"wikiann-{lang}-test-{n}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict] = []
    while len(rows) < n:
        q = urllib.parse.urlencode({"dataset": "unimelb-nlp/wikiann", "config": lang, "split": "test",
                                    "offset": len(rows), "length": min(100, n - len(rows))})
        req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "entity-graph-eval/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            batch = [x["row"] for x in json.load(r)["rows"]]
        if not batch:
            break
        rows += batch
        time.sleep(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def to_text(tokens: list[str], tags: list[int]) -> tuple[str, set[tuple[int, int, str]]]:
    text, offs = "", []
    for t in tokens:
        if text:
            text += " "
        offs.append((len(text), len(text) + len(t)))
        text += t
    spans, cur = set(), None
    for i, tag in enumerate(tags + [0]):
        if (tag in (1, 3, 5) or tag == 0 or (cur and TAGS.get(tag) != cur[2])) and cur:
            spans.add((offs[cur[0]][0], offs[cur[1]][1], cur[2]))
            cur = None
        if tag in (1, 3, 5):
            cur = [i, i, TAGS[tag]]
        elif tag in (2, 4, 6) and cur:
            cur[1] = i
    return text, spans


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=0.4)
    a = ap.parse_args()
    from gliner import GLiNER

    from entitygraph.cheap import GLINER_MODEL, GLINER_REVISION

    model = GLiNER.from_pretrained(GLINER_MODEL, revision=GLINER_REVISION).eval()
    out = {"corpus": "WikiANN (unimelb-nlp/wikiann), test split, first N sentences per language",
           "license_note": "dataset card: license unknown; sentences fetched at run time, not redistributed",
           "model": f"{GLINER_MODEL}@{GLINER_REVISION[:12]}", "labels": sorted(GLINER), "threshold": a.threshold,
           "n_per_language": a.n, "languages": {}}
    for lang in LANGS:
        rows = fetch(lang, a.n)
        pairs, t0 = [], time.perf_counter()
        for r in rows:
            text, gold = to_text(r["tokens"], r["ner_tags"])
            ents = model.predict_entities(text, list(GLINER), threshold=a.threshold, flat_ner=True)
            pairs.append((gold, {(e["start"], e["end"], GLINER[e["label"]]) for e in ents}))
        res = micro(pairs)
        res["by_type"] = {t: micro(({g for g in gs if g[2] == t}, {p for p in ps if p[2] == t}) for gs, ps in pairs)["f1"]
                          for t in ("PER", "ORG", "LOC")}
        res["sentences"] = len(rows)
        res["_seconds"] = round(time.perf_counter() - t0, 1)
        out["languages"][lang] = res
        print(lang, res["f1"], res["by_type"], flush=True)
    write_json(HOME / "evals" / "results" / "wikiann.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
