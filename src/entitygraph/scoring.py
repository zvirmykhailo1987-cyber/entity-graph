# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Exact-match scoring of mentions and relations, and small statistics helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from entitygraph.ontology import Extraction


def gold_sets(doc: dict[str, Any]) -> tuple[set[tuple], set[tuple]]:
    ms = {(m["start"], m["end"], m["type"]) for m in doc["mentions"]}
    span = [(m["start"], m["end"]) for m in doc["mentions"]]
    rs = {(span[r["head"]], r["type"], span[r["tail"]]) for r in doc["relations"]}
    return ms, rs


def pred_sets(ex: Extraction) -> tuple[set[tuple], set[tuple]]:
    ms = {(m.start, m.end, m.type) for m in ex.mentions}
    span = [(m.start, m.end) for m in ex.mentions]
    rs = {(span[r.head], r.type, span[r.tail]) for r in ex.relations}
    return ms, rs


def prf(tp: int, n_pred: int, n_gold: int) -> dict[str, float]:
    p = tp / n_pred if n_pred else 1.0
    r = tp / n_gold if n_gold else 1.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "predicted": n_pred, "gold": n_gold}


def doc_correct(doc: dict[str, Any], ex: Extraction) -> bool:
    gm, gr = gold_sets(doc)
    pm, pr = pred_sets(ex)
    return gm == pm and gr == pr


def micro(pairs: Iterable[tuple[set, set]]) -> dict[str, float]:
    tp = npred = ngold = 0
    for gold, pred in pairs:
        tp += len(gold & pred)
        npred += len(pred)
        ngold += len(gold)
    return prf(tp, npred, ngold)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)
