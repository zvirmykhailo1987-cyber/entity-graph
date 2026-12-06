# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Entity resolution across documents and languages.

1. Mentions linked to the same Wikidata item are one entity.
2. NIL mentions are blocked by type and the consonant keys of their transliterated words (Ткачук, Tkaczuk
   and Tkachuk share ``tkhk``), so only plausible pairs are scored.
3. A pair scores by Jaro-Winkler on transliteration skeletons and the cosine of name embeddings; a mention of
   one word that equals the last word of a multi-word name of the same type (a surname after a full name)
   counts as a strong match.
4. Pairs above a threshold chosen on the development split are joined with union-find.

Also: the metrics (pairwise precision/recall/F1 and B-cubed).
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from entitygraph.embed import Embedder
from entitygraph.strsim import jaro_winkler
from entitygraph.translit import block_keys, skeleton


@dataclass
class MentionRef:
    uid: str  # doc_id:index
    text: str
    type: str
    qid: str | None


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.p = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def pair_score(a: str, b: str, ea: np.ndarray, eb: np.ndarray) -> float:
    sa, sb = skeleton(a), skeleton(b)
    wa, wb = sa.split(), sb.split()
    if wa and wb and ((len(wa) == 1 < len(wb) and wa[0] == wb[-1]) or (len(wb) == 1 < len(wa) and wb[0] == wa[-1])):
        return 0.95
    return 0.6 * jaro_winkler(sa, sb) + 0.4 * float(ea @ eb)


def resolve(mentions: list[MentionRef], embedder: Embedder, threshold: float = 0.8) -> dict[str, str]:
    """Return mention uid -> entity id (``wd:Q..`` when linked, ``nil:<type>:<n>`` otherwise)."""
    uf = UnionFind([m.uid for m in mentions])
    first_by_qid: dict[str, str] = {}
    for m in mentions:
        if m.qid:
            if m.qid in first_by_qid:
                uf.union(first_by_qid[m.qid], m.uid)
            else:
                first_by_qid[m.qid] = m.uid
    nil = [m for m in mentions if not m.qid]
    emb = embedder.encode([m.text for m in nil], kind="query") if nil else np.zeros((0, 1))
    blocks: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, m in enumerate(nil):
        for k in block_keys(m.text):
            blocks[(m.type, k)].append(i)
    scored: set[tuple[int, int]] = set()
    for idx in blocks.values():
        for i, j in itertools.combinations(sorted(set(idx)), 2):
            if (i, j) in scored:
                continue
            scored.add((i, j))
            if pair_score(nil[i].text, nil[j].text, emb[i], emb[j]) >= threshold:
                uf.union(nil[i].uid, nil[j].uid)
    out: dict[str, str] = {}
    names: dict[str, str] = {}
    for m in mentions:
        root = uf.find(m.uid)
        if root not in names:
            linked = next((x.qid for x in mentions if x.qid and uf.find(x.uid) == root), None)
            names[root] = f"wd:{linked}" if linked else f"nil:{m.type.lower()}:{len(names):05d}"
        out[m.uid] = names[root]
    return out


def candidate_pairs(mentions: list[MentionRef]) -> int:
    """How many pairs blocking leaves to score (versus n*(n-1)/2)."""
    blocks: dict[tuple[str, str], set[int]] = defaultdict(set)
    for i, m in enumerate(mentions):
        if not m.qid:
            for k in block_keys(m.text):
                blocks[(m.type, k)].add(i)
    return len({p for idx in blocks.values() for p in itertools.combinations(sorted(idx), 2)})


def cluster_metrics(gold: dict[str, str], pred: dict[str, str]) -> dict[str, float]:
    """Pairwise precision/recall/F1 and B-cubed precision/recall/F1 over the same mentions."""
    uids = sorted(gold)
    g_cl: dict[str, set[str]] = defaultdict(set)
    p_cl: dict[str, set[str]] = defaultdict(set)
    for u in uids:
        g_cl[gold[u]].add(u)
        p_cl[pred[u]].add(u)

    def pairs(cl: dict[str, set[str]]) -> set[tuple[str, str]]:
        return {p for members in cl.values() for p in itertools.combinations(sorted(members), 2)}

    gp, pp = pairs(g_cl), pairs(p_cl)
    tp = len(gp & pp)
    prec = tp / len(pp) if pp else 1.0
    rec = tp / len(gp) if gp else 1.0
    bp = br = 0.0
    for u in uids:
        g, p = g_cl[gold[u]], p_cl[pred[u]]
        inter = len(g & p)
        bp += inter / len(p)
        br += inter / len(g)
    bp, br = bp / len(uids), br / len(uids)

    def f1(a: float, b: float) -> float:
        return 2 * a * b / (a + b) if a + b else 0.0

    return {"pairwise_precision": round(prec, 4), "pairwise_recall": round(rec, 4), "pairwise_f1": round(f1(prec, rec), 4),
            "b3_precision": round(bp, 4), "b3_recall": round(br, 4), "b3_f1": round(f1(bp, br), 4),
            "mentions": len(uids), "gold_entities": len(g_cl), "predicted_entities": len(p_cl)}
