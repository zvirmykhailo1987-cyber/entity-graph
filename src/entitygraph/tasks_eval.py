# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Evaluation pieces shared by training (development split) and evals (holdout): linking, resolution,
dedup and narratives, each on gold inputs so that one component's error does not hide another's."""

from __future__ import annotations

from typing import Any

import numpy as np

from entitygraph.embed import Embedder
from entitygraph.link import Linker
from entitygraph.ontology import sentence_of
from entitygraph.resolve import MentionRef, candidate_pairs, cluster_metrics, resolve
from entitygraph.scoring import wilson


def gold_mentions(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for d in docs:
        for i, m in enumerate(d["mentions"]):
            s, e = sentence_of(d["text"], m["start"])
            out.append({"uid": f"{d['id']}:{i}", "text": m["text"], "type": m["type"], "qid": m["qid"],
                        "cluster": m["cluster"], "context": d["text"][s:e], "lang": d["lang"]})
    return out


def link_predictions(linker: Linker, gms: list[dict[str, Any]]) -> list[str | None]:
    cache: dict[tuple[str, str, str], str | None] = {}
    out = []
    for g in gms:
        key = (g["text"], g["type"], g["context"])
        if key not in cache:
            cache[key] = linker.link(g["text"], g["type"], g["context"])[0]
        out.append(cache[key])
    return out


def link_metrics(gms: list[dict[str, Any]], preds: list[str | None]) -> dict[str, Any]:
    linked = [(g, p) for g, p in zip(gms, preds, strict=True) if g["qid"]]
    nil = [(g, p) for g, p in zip(gms, preds, strict=True) if not g["qid"]]
    k = sum(1 for g, p in linked if p == g["qid"])
    kn = sum(1 for _, p in nil if p is None)
    by_lang = {}
    for lang in sorted({g["lang"] for g in gms}):
        ll = [(g, p) for g, p in linked if g["lang"] == lang]
        by_lang[lang] = round(sum(1 for g, p in ll if p == g["qid"]) / len(ll), 4) if ll else None
    wrong = [{"text": g["text"], "gold": g["qid"], "pred": p} for g, p in linked if p != g["qid"]]
    return {"acc_at_1": round(k / len(linked), 4) if linked else None, "acc_at_1_ci95": wilson(k, len(linked)),
            "linkable_mentions": len(linked), "nil_mentions": len(nil),
            "nil_correct": round(kn / len(nil), 4) if nil else None,
            "linked_to_wrong_item": sum(1 for g, p in linked if p is not None and p != g["qid"]),
            "linkable_left_nil": sum(1 for g, p in linked if p is None),
            "nil_linked_to_an_item": sum(1 for _, p in nil if p is not None),
            "acc_at_1_by_language": by_lang, "errors_sample": wrong[:15]}


def er_metrics(gms: list[dict[str, Any]], preds: list[str | None], embedder: Embedder, threshold: float) -> dict[str, Any]:
    refs = [MentionRef(g["uid"], g["text"], g["type"], p) for g, p in zip(gms, preds, strict=True)]
    pred = resolve(refs, embedder, threshold)
    gold = {g["uid"]: g["cluster"] for g in gms}
    res = cluster_metrics(gold, pred)
    nil_refs = [r for r in refs if not r.qid]
    res["blocking"] = {"nil_mentions": len(nil_refs), "pairs_scored": candidate_pairs(refs),
                       "all_pairs": len(nil_refs) * (len(nil_refs) - 1) // 2}
    gold_nil = {g["uid"]: g["cluster"] for g in gms if not g["qid"]}
    res["nil_only"] = cluster_metrics(gold_nil, {u: pred[u] for u in gold_nil}) if gold_nil else None
    return res


def dedup_eval(docs: list[dict[str, Any]], vecs: np.ndarray, threshold: float) -> dict[str, Any]:
    family = {}
    for d in docs:
        family[d["id"]] = family.get(d["dup_of"], d["dup_of"]) if d["dup_of"] else d["id"]
    tp = fp = fn = 0
    for i, d in enumerate(docs):
        pred = None
        if i:
            sims = vecs[:i] @ vecs[i]
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                pred = docs[j]["id"]
        is_dup = d["dup_of"] is not None
        if pred and is_dup and family[pred] == family[d["id"]]:
            tp += 1
        else:
            fp += 1 if pred else 0
            fn += 1 if is_dup else 0
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "duplicates": sum(1 for d in docs if d["dup_of"]), "tp": tp, "fp": fp, "fn": fn, "threshold": threshold}


def narrative_accuracy(docs: list[dict[str, Any]], preds: list[str | None]) -> dict[str, Any]:
    k = sum(1 for d, p in zip(docs, preds, strict=True) if d["narrative"] == p)
    with_n = [(d, p) for d, p in zip(docs, preds, strict=True) if d["narrative"]]
    false_alarm = sum(1 for d, p in zip(docs, preds, strict=True) if not d["narrative"] and p)
    return {"accuracy": round(k / len(docs), 4), "ci95": wilson(k, len(docs)),
            "recall_on_docs_with_narrative": round(sum(1 for d, p in with_n if p == d["narrative"]) / len(with_n), 4) if with_n else None,
            "false_alarms_on_docs_without": false_alarm, "docs": len(docs), "docs_with_narrative": len(with_n)}
