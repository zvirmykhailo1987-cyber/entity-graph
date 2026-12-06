# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Entity linking to an offline Wikidata snapshot (CC0), with NIL.

Candidates come from three generators: the exact name key, the consonant key of the transliterated skeleton
(Києві, Kijowie and Kiev all give ``kv``), and the nearest names by embedding. Each candidate is scored by
string similarity of skeletons, embedding similarity of the names, type agreement and the similarity of the
mention's sentence to the item's English description (which separates Lviv the city from Lviv Oblast and
Rome from Rome, Georgia). Below a threshold chosen on the development split the mention is NIL.

Optionally, aliases mined from the development split's gold annotations are added (abbreviations such as
BERS or EBOR that Wikidata does not list); results are reported with and without them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from entitygraph.embed import Embedder
from entitygraph.paths import KB_FILE
from entitygraph.strsim import jaro_winkler
from entitygraph.translit import consonants, name_key, skeleton


@dataclass
class KBItem:
    qid: str
    type: str | None
    names: list[str]
    description: str
    labels: dict[str, str] = field(default_factory=dict)  # language -> Wikidata label

    def label(self, lang: str) -> str:
        return self.labels.get(lang) or self.labels.get("en") or self.names[0]


@dataclass
class Candidate:
    qid: str
    score: float
    parts: dict[str, float] = field(default_factory=dict)


def load_kb(path: Path = KB_FILE) -> list[KBItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        names = [v for v in r["labels"].values() if v] + [a for vs in r["aliases"].values() for a in vs]
        names = list(dict.fromkeys(n for n in names if len(n) > 1))
        if names:
            items.append(KBItem(r["qid"], r["type"], names, r["description_en"], {k: v for k, v in r["labels"].items() if v}))
    return items


def ckey(text: str) -> str:
    return " ".join(consonants(w) for w in skeleton(text, strip_endings=False).split())


class Linker:
    def __init__(self, kb: list[KBItem], embedder: Embedder, threshold: float = 0.55,
                 extra_aliases: dict[str, str] | None = None, w_ctx: float = 0.15) -> None:
        self.kb = {it.qid: it for it in kb}
        self.embedder, self.threshold, self.w_ctx = embedder, threshold, w_ctx
        self.alias_count = 0
        for alias, qid in (extra_aliases or {}).items():
            if qid in self.kb and alias not in self.kb[qid].names:
                self.kb[qid].names.append(alias)
                self.alias_count += 1
        self.by_key: dict[str, set[str]] = {}
        self.by_ckey: dict[str, set[str]] = {}
        self.name_rows: list[tuple[str, str]] = []
        for it in self.kb.values():
            for n in it.names:
                self.by_key.setdefault(name_key(n), set()).add(it.qid)
                self.by_ckey.setdefault(ckey(n), set()).add(it.qid)
                self.name_rows.append((it.qid, n))
        self.name_emb = embedder.encode([n for _, n in self.name_rows], kind="query")
        self.desc_qids = list(self.kb)
        self.desc_emb = embedder.encode([self.kb[q].description or q for q in self.desc_qids], kind="passage")

    def candidates(self, text: str, etype: str | None, context: str, k: int = 8) -> list[Candidate]:
        cands = set(self.by_key.get(name_key(text), set())) | set(self.by_ckey.get(ckey(text), set()))
        q = self.embedder.encode([text], kind="query")[0]
        sims = self.name_emb @ q
        for i in np.argsort(-sims)[:k]:
            cands.add(self.name_rows[i][0])
        ctx = self.embedder.encode([context], kind="query")[0]
        sk = skeleton(text)
        out = []
        for qid in cands:
            it = self.kb[qid]
            rows = [i for i, (qq, _) in enumerate(self.name_rows) if qq == qid]
            emb = float(max(sims[i] for i in rows))
            string = max(jaro_winkler(sk, skeleton(n)) for n in it.names)
            exact = 1.0 if name_key(text) in {name_key(n) for n in it.names} else 0.0
            typ = 0.0 if etype is None or it.type is None else (1.0 if it.type == etype else -1.0)
            dctx = float(self.desc_emb[self.desc_qids.index(qid)] @ ctx)
            parts = {"string": string, "emb": emb, "exact": exact, "type": typ, "context": dctx}
            score = 0.35 * string + 0.3 * emb + 0.2 * exact + 0.1 * typ + self.w_ctx * dctx
            out.append(Candidate(qid, round(score, 5), parts))
        return sorted(out, key=lambda c: (-c.score, c.qid))

    def link(self, text: str, etype: str | None, context: str) -> tuple[str | None, list[Candidate]]:
        cands = self.candidates(text, etype, context)
        if cands and cands[0].score >= self.threshold:
            return cands[0].qid, cands
        return None, cands
