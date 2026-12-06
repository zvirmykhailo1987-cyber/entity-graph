# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Fit everything that is fitted, on the development split only, and freeze it in models/.

Thresholds (narrative, dedup, linking, resolution) by grid search; aliases mined from development gold;
the router trained with PyTorch. The holdout split is not read here.

    python -m entitygraph.train            # writes models/config.json and models/router-<embedder>.json
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from entitygraph.cheap import NarrativeMatcher, get_ner
from entitygraph.corpus import load_split, ner_predictions, write_json
from entitygraph.embed import get_embedder
from entitygraph.extract import cheap_extract
from entitygraph.link import Linker, load_kb
from entitygraph.ontology import Extraction
from entitygraph.paths import MODELS
from entitygraph.router import N_SIGNALS, signals, train
from entitygraph.scoring import doc_correct, gold_sets, micro
from entitygraph.tasks_eval import (
    dedup_eval,
    er_metrics,
    gold_mentions,
    link_metrics,
    narrative_accuracy,
)
from entitygraph.translit import name_key


def mine_aliases(gms: list[dict[str, Any]], linker: Linker) -> dict[str, str]:
    """Surface forms in development gold that the KB does not list, mapped to their item (one item only)."""
    seen: dict[str, set[str]] = {}
    for g in gms:
        if g["qid"]:
            seen.setdefault(g["text"], set()).add(g["qid"])
    out = {}
    for text, qids in sorted(seen.items()):
        if len(qids) == 1:
            qid = next(iter(qids))
            if name_key(text) not in {name_key(n) for n in linker.kb[qid].names}:
                out[text] = qid
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--ner", default=None)
    a = ap.parse_args(argv)
    emb = get_embedder(a.embedder)
    ner = get_ner(a.ner)
    docs = load_split("dev")
    print(f"dev: {len(docs)} docs, embedder {emb.name}, ner {ner.name}", flush=True)
    preds, _ = ner_predictions("dev", docs, ner)

    # NER confidence threshold (GLiNER is cached at 0.2; greedy decoding makes the filter exact)
    def ner_f1(t: float) -> float:
        return micro((gold_sets(d)[0], {(m.start, m.end, m.type) for m in ms if m.confidence >= t})
                     for d, ms in zip(docs, preds, strict=True))["f1"]

    best_ner_t = float(max(np.round(np.arange(0.2, 0.91, 0.05), 2), key=lambda t: (ner_f1(float(t)), -t)))
    print("ner threshold", best_ner_t, ner_f1(best_ner_t), flush=True)

    # narratives: one threshold over sentence-to-description similarity
    nm = NarrativeMatcher(emb, 0.0)
    scored = []
    for d in docs:
        sc = nm.scores(d["text"])
        scored.append((nm.keys[int(np.argmax(sc))], float(sc.max())))
    best_nt = max(np.round(np.arange(0.70, 0.96, 0.005), 3),
                  key=lambda t: (sum(1 for d, (k, s) in zip(docs, scored, strict=True) if d["narrative"] == (k if s >= t else None)), -t))
    nm.threshold = float(best_nt)
    narr = narrative_accuracy(docs, [k if s >= best_nt else None for k, s in scored])
    print("narrative", best_nt, narr["accuracy"], flush=True)

    # dedup
    vecs = emb.encode([d["text"] for d in docs], kind="query")
    best_dt = max(np.round(np.arange(0.80, 0.999, 0.005), 3), key=lambda t: (dedup_eval(docs, vecs, float(t))["f1"], t))
    dd = dedup_eval(docs, vecs, float(best_dt))
    print("dedup", best_dt, dd["f1"], flush=True)

    # linking: aliases from development gold, then a threshold
    gms = gold_mentions(docs)
    base = Linker(load_kb(), emb, 0.0)
    aliases = mine_aliases(gms, base)
    linker = Linker(load_kb(), emb, 0.0, aliases)
    cands = []
    for g in gms:
        c = linker.candidates(g["text"], g["type"], g["context"])
        cands.append((c[0].qid, c[0].score) if c else (None, 0.0))

    def link_acc(t: float) -> int:
        return sum(1 for g, (q, s) in zip(gms, cands, strict=True) if (q if s >= t else None) == g["qid"])

    best_lt = float(max(np.round(np.arange(0.30, 0.95, 0.01), 2), key=lambda t: (link_acc(float(t)), -t)))
    linker.threshold = best_lt
    lpred = [q if s >= best_lt else None for q, s in cands]
    lm = link_metrics(gms, lpred)
    print("link", best_lt, lm["acc_at_1"], lm["nil_correct"], flush=True)

    # resolution on gold mentions with the predicted links
    best_rt, best_er = 0.8, None
    for t in np.round(np.arange(0.70, 0.99, 0.01), 2):
        er = er_metrics(gms, lpred, emb, float(t))
        if best_er is None or er["b3_f1"] > best_er["b3_f1"]:
            best_rt, best_er = float(t), er
    print("resolve", best_rt, best_er["b3_f1"] if best_er else None, flush=True)

    # router: target = the cheap path got the document wrong
    feats, labels = [], []
    dvecs = emb.encode([d["text"] for d in docs], kind="query")
    for d, ms, v in zip(docs, preds, dvecs, strict=True):
        ex: Extraction = cheap_extract(d["id"], d["text"], ner, nm, mentions=ms, min_conf=best_ner_t)
        feats.append(np.concatenate([v, signals(d["text"], d["lang"], ex)]))
        labels.append(0 if doc_correct(d, ex) else 1)
    x, y = np.stack(feats).astype(np.float32), np.array(labels)
    router = train(x, y, emb.dim)
    router.meta.update({"embedder": emb.name, "ner": ner.name, "features": emb.dim + N_SIGNALS})
    router.save(MODELS / f"router-{emb.name}.json")
    print("router", router.threshold, router.meta["validation"], "positives", int(y.sum()), "of", len(y), flush=True)

    cfg = {"embedder": emb.name, "ner": ner.name, "ner_threshold": best_ner_t, "narrative_threshold": float(best_nt), "dedup_threshold": float(best_dt),
           "link_threshold": best_lt, "resolve_threshold": best_rt, "aliases": aliases,
           "fitted_on": "dev (seed 11, 600 docs)",
           "dev_scores": {"narrative": narr, "dedup": dd, "link": {k: v for k, v in lm.items() if k != "errors_sample"},
                          "resolve": best_er, "cheap_docs_wrong": int(y.sum())}}
    write_json(MODELS / f"config-{emb.name}.json", cfg)
    print(json.dumps({k: v for k, v in cfg.items() if k not in ("aliases", "dev_scores")}), f"aliases={len(aliases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
