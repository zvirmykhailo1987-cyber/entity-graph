# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The cheap path: a small NER model, rules for relations, embeddings for narratives.

NER is GLiNER multi v2.1 (Apache-2.0, zero-shot labels, CPU). ``GazetteerNER`` is an offline stand-in for
unit tests: KB names plus a capitalised-pair heuristic for people; no published number uses it unless the
result file says so. Relations are read by type constraints and trigger words inside one sentence, which is
exactly where the cheap path is expected to fail (an event named in one sentence and the organisation in the
next) and where the router should send the document on.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from entitygraph.embed import Embedder
from entitygraph.ontology import (
    NARRATIVES,
    RELATIONS,
    Mention,
    Relation,
    sentence_of,
    sentence_spans,
)
from entitygraph.paths import KB_FILE
from entitygraph.translit import name_key

GLINER_MODEL = os.environ.get("ENTITYGRAPH_GLINER_MODEL", "urchade/gliner_multi-v2.1")
GLINER_REVISION = os.environ.get("ENTITYGRAPH_GLINER_REVISION", "443d26d654e0324125a96bebd8e796c14ff2efe6")
GLINER_LABELS = {"person": "Person", "organization": "Org", "location": "Location", "event": "Event"}
FUND_TRIGGERS = re.compile(
    r"фінанс|кредит|кошт|финанс|средств|fund|loan|money|finanz|prestit|fondi|finans|kredyt|środk", re.I)
LENDER_PREP = re.compile(r"(?:від|от|from|da|od)\s*$", re.I)


class NER(Protocol):
    name: str

    def predict(self, texts: list[str]) -> list[list[Mention]]: ...


class GlinerNER:
    name = "gliner_multi-v2.1"

    def __init__(self, threshold: float = 0.2) -> None:
        # Decoding is greedy by score, so keeping spans >= t from a 0.2 decoding equals decoding at t >= 0.2:
        # one cached prediction serves every threshold tried on the development split.
        from gliner import GLiNER

        self.model = GLiNER.from_pretrained(GLINER_MODEL, revision=GLINER_REVISION)
        self.model.eval()
        self.threshold = threshold

    def predict(self, texts: list[str]) -> list[list[Mention]]:
        out = []
        for t in texts:
            ents = self.model.predict_entities(t, list(GLINER_LABELS), threshold=self.threshold, flat_ner=True)
            ms = [Mention(start=e["start"], end=e["end"], text=t[e["start"] : e["end"]], type=GLINER_LABELS[e["label"]],
                          confidence=round(float(e["score"]), 4)) for e in ents]
            out.append(sorted(ms, key=lambda m: m.start))
        return out


class GazetteerNER:
    """Offline stand-in: longest KB name match per position, then capitalised pairs as people."""

    name = "gazetteer"

    def __init__(self) -> None:
        names: dict[str, str] = {}
        for line in KB_FILE.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row.get("type"):
                continue
            for _lg, v in row["labels"].items():
                if v:
                    names.setdefault(v, row["type"])
            for vs in row["aliases"].values():
                for v in vs:
                    if len(v) > 1:
                        names.setdefault(v, row["type"])
        self.patterns = sorted(names.items(), key=lambda kv: -len(kv[0]))
        from entitygraph.link import ckey

        self.one_word = {ckey(n): t for n, t in names.items() if " " not in n and t == "Location" and len(n) > 3}

    def predict(self, texts: list[str]) -> list[list[Mention]]:
        from entitygraph.link import ckey

        out = []
        for t in texts:
            taken = [False] * len(t)
            ms: list[Mention] = []
            for name, etype in self.patterns:
                for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", t):
                    if not any(taken[m.start() : m.end()]):
                        ms.append(Mention(start=m.start(), end=m.end(), text=name, type=etype, confidence=0.9))
                        taken[m.start() : m.end()] = [True] * (m.end() - m.start())
            for m in re.finditer(r"(?<!\w)[A-ZА-ЯІЇЄҐŁŚŻŹ][\wʼ’]{3,}", t):  # inflected place names: Львові, Kijowie
                if not any(taken[m.start() : m.end()]) and ckey(m.group(0)) in self.one_word:
                    ms.append(Mention(start=m.start(), end=m.end(), text=m.group(0), type="Location", confidence=0.6))
                    taken[m.start() : m.end()] = [True] * (m.end() - m.start())
            for m in re.finditer(r"(?<![\w(])([A-ZА-ЯІЇЄҐŁŚŻŹ][a-zа-яіїєґ’ł]+ [A-ZА-ЯІЇЄҐŁŚŻŹ][a-zа-яіїєґ’łćńóśźż]+)", t):
                if not any(taken[m.start() : m.end()]):
                    ms.append(Mention(start=m.start(), end=m.end(), text=m.group(1), type="Person", confidence=0.5))
            out.append(sorted(ms, key=lambda m: m.start))
        return out


def rule_relations(text: str, mentions: list[Mention]) -> list[Relation]:
    """Type constraints plus trigger words, one sentence at a time; nearest preceding head wins."""
    rels: list[Relation] = []
    for s, e in sentence_spans(text):
        idx = [i for i, m in enumerate(mentions) if s <= m.start < e]
        sent = text[s:e]
        funding = bool(FUND_TRIGGERS.search(sent))
        people = [i for i in idx if mentions[i].type == "Person"]
        orgs = [i for i in idx if mentions[i].type == "Org"]
        locs = [i for i in idx if mentions[i].type == "Location"]
        events = [i for i in idx if mentions[i].type == "Event"]
        for p in people:
            after = [o for o in orgs if mentions[o].start > mentions[p].start]
            if after:
                rels.append(Relation(head=p, tail=after[0], type="AFFILIATED_WITH", sentence=sent))
        for loc in locs:
            before = [o for o in orgs if mentions[o].start < mentions[loc].start]
            if before:
                rels.append(Relation(head=before[-1], tail=loc, type="FUNDS" if funding else "LOCATED_IN", sentence=sent))
        if funding and len(orgs) >= 2 and not locs:
            lender = next((o for o in orgs if LENDER_PREP.search(text[s : mentions[o].start])), orgs[-1])
            for o in orgs:
                if o != lender:
                    rels.append(Relation(head=lender, tail=o, type="FUNDS", sentence=sent))
        for ev in events:
            heads = people or orgs
            if heads:
                rels.append(Relation(head=heads[0], tail=ev, type="INVOLVED_IN", sentence=sent))
    return [r for r in rels if valid_relation(r, mentions)]


def valid_relation(r: Relation, mentions: list[Mention]) -> bool:
    if not (0 <= r.head < len(mentions) and 0 <= r.tail < len(mentions)) or r.head == r.tail:
        return False
    heads, tails = RELATIONS[r.type]
    return mentions[r.head].type in heads and mentions[r.tail].type in tails


class NarrativeMatcher:
    """Each sentence against an English description of each narrative; the best above a threshold wins."""

    def __init__(self, embedder: Embedder, threshold: float) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.keys = sorted(NARRATIVES)
        self.matrix = embedder.encode([NARRATIVES[k] for k in self.keys], kind="passage")

    def scores(self, text: str) -> np.ndarray:
        sents = [text[s:e] for s, e in sentence_spans(text)] or [text]
        return (self.embedder.encode(sents, kind="query") @ self.matrix.T).max(axis=0)

    def predict(self, text: str) -> tuple[str | None, float]:
        sc = self.scores(text)
        best = int(np.argmax(sc))
        return (self.keys[best] if sc[best] >= self.threshold else None), float(sc[best])


@lru_cache(maxsize=2)
def get_ner(name: str | None = None) -> NER:
    name = name or os.environ.get("ENTITYGRAPH_NER", "gliner")
    return GazetteerNER() if name == "gazetteer" else GlinerNER()


def mention_key(m: Mention) -> tuple[int, int, str]:
    return (m.start, m.end, m.type)


def surface(m: Mention) -> str:
    return name_key(m.text)


__all__ = ["GazetteerNER", "GlinerNER", "NarrativeMatcher", "get_ner", "rule_relations", "sentence_of", "valid_relation"]
