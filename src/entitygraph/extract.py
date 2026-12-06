# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Both extraction paths produce the same ``Extraction``; spans always point into the original text."""

from __future__ import annotations

import re
import time

from entitygraph.cheap import NER, NarrativeMatcher, rule_relations, valid_relation
from entitygraph.llm import LLMClient, LLMUnavailable
from entitygraph.ontology import Extraction, Mention, Relation, sentence_of


def cheap_extract(doc_id: str, text: str, ner: NER, narratives: NarrativeMatcher,
                  mentions: list[Mention] | None = None, min_conf: float = 0.0) -> Extraction:
    t0 = time.perf_counter()
    ms = mentions if mentions is not None else ner.predict([text])[0]
    ms = [m for m in ms if m.confidence >= min_conf]
    t1 = time.perf_counter()
    rels = rule_relations(text, ms)
    narrative, _ = narratives.predict(text)
    t2 = time.perf_counter()
    return Extraction(doc_id=doc_id, mentions=ms, relations=rels, narrative=narrative, path="cheap",
                      ms={"ner": (t1 - t0) * 1000, "rules": (t2 - t1) * 1000})


def _occurrences(text: str, s: str) -> list[int]:
    pat = r"(?<!\w)" + re.escape(s) + r"(?!\w)"
    hits = [m.start() for m in re.finditer(pat, text)]
    return hits or [m.start() for m in re.finditer(re.escape(s), text)]


def heavy_extract(doc_id: str, text: str, client: LLMClient, hints: list[Mention] | None = None) -> Extraction:
    """Ask the model; map each entity onto every place its text occurs; pick, for each relation, the pair of
    occurrences closest to each other inside one sentence."""
    t0 = time.perf_counter()
    res = client.extract(text, [(m.text, m.type) for m in hints] if hints else None)
    mentions: list[Mention] = []
    occ_of: list[list[int]] = []  # model entity -> mention indexes
    seen: dict[tuple[int, int], int] = {}
    for e in res.data["entities"]:
        idxs = []
        for start in _occurrences(text, e["text"]):
            key = (start, start + len(e["text"]))
            if key not in seen:
                seen[key] = len(mentions)
                mentions.append(Mention(start=key[0], end=key[1], text=e["text"], type=e["type"], confidence=0.8))
            idxs.append(seen[key])
        occ_of.append(idxs)
    # drop mentions nested inside a longer one
    keep = [i for i, m in enumerate(mentions)
            if not any(o is not m and o.start <= m.start and m.end <= o.end and (o.end - o.start) > (m.end - m.start)
                       for o in mentions)]
    remap = {old: new for new, old in enumerate(sorted(keep, key=lambda i: mentions[i].start))}
    final = [mentions[i] for i in sorted(keep, key=lambda i: mentions[i].start)]
    rels: list[Relation] = []
    for r in res.data["relations"]:
        pairs = [(remap[h], remap[t]) for h in occ_of[r["head"]] for t in occ_of[r["tail"]] if h in remap and t in remap]
        same = [(h, t) for h, t in pairs if sentence_of(text, final[h].start) == sentence_of(text, final[t].start)]
        pool = same or pairs
        if not pool:
            continue
        h, t = min(pool, key=lambda p: abs(final[p[0]].start - final[p[1]].start))
        s, e = sentence_of(text, final[t].start)
        rel = Relation(head=h, tail=t, type=r["type"], sentence=text[s:e])
        if valid_relation(rel, final) and not any(x.head == h and x.tail == t and x.type == rel.type for x in rels):
            rels.append(rel)
    narrative = None if res.data["narrative"] == "none" else res.data["narrative"]
    return Extraction(doc_id=doc_id, mentions=final, relations=rels, narrative=narrative, path="heavy",
                      tokens_in=res.tokens_in, tokens_out=res.tokens_out, llm_attempts=res.attempts,
                      ms={"llm": res.ms, "llm_wall": (time.perf_counter() - t0) * 1000})


def heavy_or_fallback(doc_id: str, text: str, client: LLMClient, cheap: Extraction) -> Extraction:
    """The heavy path, or the cheap result marked ``heavy_failed`` when no model answers."""
    try:
        return heavy_extract(doc_id, text, client, cheap.mentions)
    except LLMUnavailable as e:
        tin, tout, ms = e.spent
        return cheap.model_copy(update={"path": "heavy_failed", "tokens_in": tin, "tokens_out": tout,
                                        "ms": {**cheap.ms, "llm": ms}})


MERGES = ("replace", "union", "fill")


def merge(cheap: Extraction, heavy: Extraction, how: str = "replace") -> Extraction:
    """Combine the two paths for a document the router sent to the model.

    ``replace``: the model's extraction as it is. ``union``: the cheap mentions and relations, plus every model
    relation whose two ends fall on cheap mentions. ``fill``: the same, but model relations only in sentences where
    the cheap path found none. In ``union`` and ``fill`` the model adds and never removes, and the cheap narrative
    stands unless the cheap path found none.
    """
    if how == "replace" or heavy.path != "heavy":
        return heavy
    if how not in MERGES:
        raise ValueError(how)

    def on_cheap(m: Mention) -> int | None:
        best = [i for i, c in enumerate(cheap.mentions) if c.start < m.end and m.start < c.end]
        same = [i for i in best if cheap.mentions[i].type == m.type]
        return (same or best or [None])[0]

    rels = list(cheap.relations)
    busy = {r.sentence for r in cheap.relations}
    for r in heavy.relations:
        h, t = on_cheap(heavy.mentions[r.head]), on_cheap(heavy.mentions[r.tail])
        if h is None or t is None or h == t:
            continue
        if how == "fill" and r.sentence in busy:
            continue
        rel = Relation(head=h, tail=t, type=r.type, sentence=r.sentence)
        if valid_relation(rel, cheap.mentions) and not any(x.head == h and x.tail == t and x.type == r.type for x in rels):
            rels.append(rel)
    return cheap.model_copy(update={
        "relations": rels, "narrative": cheap.narrative or heavy.narrative, "path": "heavy",
        "tokens_in": heavy.tokens_in, "tokens_out": heavy.tokens_out, "llm_attempts": heavy.llm_attempts,
        "ms": {**cheap.ms, **heavy.ms}})
