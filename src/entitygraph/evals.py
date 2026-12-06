# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Evaluate on a split the fitting never saw, and write every number the README quotes.

Systems compared on the same documents:
  cheap   GLiNER + rules for every document
  llm     the local model for every document ("LLM only")
  routed  the router decides per document; the model where it says so, GLiNER elsewhere
  oracle  the model exactly where the cheap path is wrong (an upper bound on routing, not a system)

    python -m entitygraph.evals                      # holdout, e5 + GLiNER, model answers from cassettes or live
    ENTITYGRAPH_REPLAY_ONLY=1 python -m entitygraph.evals --verify   # CI: no model calls, numbers must match
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from entitygraph.cheap import NarrativeMatcher, get_ner
from entitygraph.corpus import load_split, ner_predictions, write_json
from entitygraph.embed import get_embedder
from entitygraph.extract import cheap_extract, heavy_or_fallback
from entitygraph.link import Linker, load_kb
from entitygraph.llm import MODEL, REFERENCE_MODEL, REFERENCE_PRICE, LLMClient, reference_cost_usd
from entitygraph.ontology import LANGS, Extraction
from entitygraph.paths import EVALS, MODELS
from entitygraph.pipeline import load_config
from entitygraph.router import Router, signals
from entitygraph.scoring import doc_correct, gold_sets, micro, percentile, pred_sets, wilson
from entitygraph.tasks_eval import dedup_eval, er_metrics, gold_mentions, link_metrics, link_predictions, narrative_accuracy


def system_metrics(docs: list[dict[str, Any]], exs: list[Extraction], heavy_mask: list[bool], ms: list[float],
                   tokens: list[tuple[int, int]]) -> dict[str, Any]:
    gs = [gold_sets(d) for d in docs]
    ps = [pred_sets(e) for e in exs]
    by_lang = {}
    for lang in LANGS:
        idx = [i for i, d in enumerate(docs) if d["lang"] == lang]
        by_lang[lang] = {"ner": micro((gs[i][0], ps[i][0]) for i in idx)["f1"],
                         "relations": micro((gs[i][1], ps[i][1]) for i in idx)["f1"], "docs": len(idx)}
    by_type = {}
    for t in ("Person", "Org", "Location", "Event"):
        by_type[t] = micro(({m for m in g[0] if m[2] == t}, {m for m in p[0] if m[2] == t}) for g, p in zip(gs, ps, strict=True))["f1"]
    correct = sum(1 for d, e in zip(docs, exs, strict=True) if doc_correct(d, e))
    n = len(docs)
    tin = sum(t[0] for t in tokens)
    tout = sum(t[1] for t in tokens)
    return {
        "ner": micro((g[0], p[0]) for g, p in zip(gs, ps, strict=True)),
        "ner_f1_by_language": {k: v["ner"] for k, v in by_lang.items()},
        "ner_f1_by_type": by_type,
        "relations": micro((g[1], p[1]) for g, p in zip(gs, ps, strict=True)),
        "relations_f1_by_language": {k: v["relations"] for k, v in by_lang.items()},
        "narrative": narrative_accuracy(docs, [e.narrative for e in exs]),
        "docs_fully_correct": correct, "docs_fully_correct_ci95": wilson(correct, n),
        "docs_to_heavy_model": int(sum(heavy_mask)), "share_to_heavy_model": round(sum(heavy_mask) / n, 4),
        "heavy_model_failed": sum(1 for e in exs if e.path == "heavy_failed"),
        "per_1000_docs": {
            "cost_usd_actual": 0.0,
            "tokens_in": round(tin / n * 1000), "tokens_out": round(tout / n * 1000),
            f"cost_usd_if_{REFERENCE_MODEL}_prices": round(reference_cost_usd(tin, tout) / n * 1000, 4),
        },
        "_timing": {"latency_ms_p50": percentile(ms, 0.5), "latency_ms_p95": percentile(ms, 0.95),
                    "compute_seconds_per_1000_docs": round(sum(ms) / n, 1)},
    }


def run(split: str, embedder_name: str | None, ner_name: str | None, llm_scope: str,
        llm_sample: int = 0, llm_model: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    emb = get_embedder(embedder_name)
    ner = get_ner(ner_name)
    cfg = load_config(emb.name)
    router = Router.load(MODELS / f"router-{emb.name}.json")
    docs = load_split(split)
    print(f"{split}: {len(docs)} docs, {emb.name}, {ner.name}, router threshold {router.threshold:.3f}", flush=True)
    preds, ner_ms = ner_predictions(split, docs, ner)
    nm = NarrativeMatcher(emb, cfg["narrative_threshold"])
    client = LLMClient(model=llm_model or MODEL)

    cheap, heavy, scores, cheap_ms, router_ms = [], [], [], [], []
    vecs = emb.encode([d["text"] for d in docs], kind="query")
    for i, (d, ms, v) in enumerate(zip(docs, preds, vecs, strict=True)):
        t0 = time.perf_counter()
        ex = cheap_extract(d["id"], d["text"], ner, nm, mentions=ms, min_conf=cfg.get("ner_threshold", 0.0))
        t1 = time.perf_counter()
        sc = float(router.scores(np.concatenate([v, signals(d["text"], d["lang"], ex)])[None, :])[0])
        t2 = time.perf_counter()
        cheap.append(ex)
        scores.append(sc)
        cheap_ms.append(ner_ms[i] + (t1 - t0) * 1000)
        router_ms.append((t2 - t1) * 1000)
    routed = [s >= router.threshold for s in scores]
    # The model on every document costs hours on a CPU; --llm-sample N calls it on the first N documents of each
    # language only (the split is already shuffled by its seed): every system is reported on that sample, and on
    # the whole split the path without the model plus the router's decisions.
    per_lang: Counter[str] = Counter()
    sample = []
    for d in docs:
        per_lang[d["lang"]] += 1
        sample.append(llm_sample <= 0 or per_lang[d["lang"]] <= llm_sample)
    for i, d in enumerate(docs):
        if sample[i] and (llm_scope == "all" or routed[i]):
            heavy.append(heavy_or_fallback(d["id"], d["text"], client, cheap[i]))
        else:
            heavy.append(None)
        if (i + 1) % 25 == 0:
            print(f"  model: {i + 1}/{len(docs)}", flush=True)

    labels = [not doc_correct(d, e) for d, e in zip(docs, cheap, strict=True)]
    n = len(docs)
    results: dict[str, Any] = {}

    def tok(e: Extraction | None) -> tuple[int, int]:
        return (e.tokens_in, e.tokens_out) if e else (0, 0)

    def llm_ms(e: Extraction | None) -> float:
        return e.ms.get("llm", 0.0) if e else 0.0

    routed_ex = [heavy[i] if routed[i] and heavy[i] else cheap[i] for i in range(n)]

    def systems(idx: list[int], with_llm: bool) -> dict[str, Any]:
        ds = [docs[i] for i in idx]
        res = {"cheap": system_metrics(ds, [cheap[i] for i in idx], [False] * len(idx),
                                       [cheap_ms[i] + router_ms[i] for i in idx], [(0, 0)] * len(idx))}
        if with_llm:
            res["llm"] = system_metrics(ds, [heavy[i] for i in idx], [True] * len(idx), [llm_ms(heavy[i]) for i in idx],
                                        [tok(heavy[i]) for i in idx])
            res["oracle"] = system_metrics(ds, [heavy[i] if labels[i] else cheap[i] for i in idx], [labels[i] for i in idx],
                                           [cheap_ms[i] + (llm_ms(heavy[i]) if labels[i] else 0) for i in idx],
                                           [tok(heavy[i]) if labels[i] else (0, 0) for i in idx])
        res["routed"] = system_metrics(ds, [routed_ex[i] for i in idx], [routed[i] for i in idx],
                                       [cheap_ms[i] + router_ms[i] + (llm_ms(heavy[i]) if routed[i] else 0) for i in idx],
                                       [tok(heavy[i]) if routed[i] else (0, 0) for i in idx])
        return res

    if all(sample):
        results.update(systems(list(range(n)), llm_scope == "all"))
    else:  # the model ran on the sample only: on the whole split only the path without it is a system
        results["cheap"] = systems(list(range(n)), False)["cheap"]
    sample_idx = [i for i in range(n) if sample[i]]
    llm_sample_systems = systems(sample_idx, True) if llm_scope == "all" and not all(sample) else None

    pos = sum(labels)
    tp = sum(1 for r, y in zip(routed, labels, strict=True) if r and y)
    helped = sum(1 for i in range(n) if routed[i] and heavy[i] and doc_correct(docs[i], heavy[i]) and labels[i])
    order = np.argsort(scores)
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    auc = (ranks[np.array(labels)].sum() - pos * (pos + 1) / 2) / (pos * (n - pos)) if 0 < pos < n else None
    router_eval = {"threshold": router.threshold, "docs_cheap_path_wrong": pos, "routed": int(sum(routed)),
                   "recall_of_wrong_docs": round(tp / pos, 4) if pos else None,
                   "precision": round(tp / sum(routed), 4) if sum(routed) else None,
                   "auc": round(float(auc), 4) if auc is not None else None,
                   "routed_docs_the_model_ran_on": sum(1 for i in range(n) if routed[i] and heavy[i]),
                   "of_those_wrong_on_the_cheap_path_the_model_got_fully_right": helped}

    llm_runs = [h for h in heavy if h is not None]
    attempts = Counter(h.llm_attempts for h in llm_runs if h.path == "heavy")
    llm_eval = {"model": client.model, "calls_documents": len(llm_runs),
                "first_answer_valid": attempts.get(1, 0), "valid_after_a_retry": sum(v for k, v in attempts.items() if k > 1),
                "failed_no_answer": sum(1 for h in llm_runs if h.path == "heavy_failed"),
                "model_seconds_total": round(sum(llm_ms(h) for h in llm_runs) / 1000, 1)}

    # components on gold inputs
    gms = gold_mentions(docs)
    kb_only = Linker(load_kb(), emb, cfg["link_threshold"])
    with_alias = Linker(load_kb(), emb, cfg["link_threshold"], cfg.get("aliases"))
    lp_kb = link_predictions(kb_only, gms)
    lp_al = link_predictions(with_alias, gms)
    components = {
        "linking_kb_only": link_metrics(gms, lp_kb),
        "linking_with_dev_aliases": {**link_metrics(gms, lp_al), "aliases": with_alias.alias_count},
        "resolution": er_metrics(gms, lp_al, emb, cfg["resolve_threshold"]),
        "resolution_kb_only_links": er_metrics(gms, lp_kb, emb, cfg["resolve_threshold"]),
        "dedup": dedup_eval(docs, vecs, cfg["dedup_threshold"]),
        "router": router_eval, "llm": llm_eval,
    }
    out = {
        "split": split, "docs": n, "mentions": len(gms), "relations": sum(len(d["relations"]) for d in docs),
        "embedder": emb.name, "ner": ner.name, "llm": client.model,
        "reference_price_usd_per_million_tokens": {"model": REFERENCE_MODEL, "in": REFERENCE_PRICE[0], "out": REFERENCE_PRICE[1]},
        "thresholds_from": cfg["fitted_on"], "systems": results, "components": components,
    }
    if llm_sample_systems is not None:
        out["llm_sample"] = {"docs": len(sample_idx), "per_language": llm_sample,
                             "how": "first N documents of each language in the seeded split order",
                             "systems": llm_sample_systems}
    rows = []
    for i, d in enumerate(docs):
        rows.append({"id": d["id"], "lang": d["lang"], "router_score": round(scores[i], 4), "routed": routed[i],
                     "cheap_correct": not labels[i], "llm_correct": doc_correct(d, heavy[i]) if heavy[i] else None,
                     "llm_path": heavy[i].path if heavy[i] else None, "llm_ms": round(llm_ms(heavy[i]), 1)})
    return out, rows


def strip_timing(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: strip_timing(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, list):
        return [strip_timing(v) for v in x]
    return x


def compare(a: Any, b: Any, path: str = "", tol: float = 0.01) -> list[str]:
    diffs: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k == "errors_sample":
                continue
            diffs += compare(a.get(k), b.get(k), f"{path}.{k}", tol)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, int | float) and isinstance(b, int | float):
        if isinstance(a, int) and isinstance(b, int):
            if abs(a - b) > max(2, 0.02 * max(abs(a), abs(b))):
                diffs.append(f"{path}: {a} != {b}")
        elif abs(a - b) > tol:
            diffs.append(f"{path}: {a} != {b}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                diffs += compare(x, y, f"{path}[{i}]", tol)
    elif a != b:
        diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--embedder", default=None)
    ap.add_argument("--ner", default=None)
    ap.add_argument("--llm", choices=["all", "routed"], default="all")
    ap.add_argument("--llm-sample", type=int, default=0, help="run 'LLM only' on the first N docs per language (0 = all)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--verify", action="store_true", help="recompute and compare with the committed file; write nothing")
    a = ap.parse_args(argv)
    out_path = a.out or EVALS / "results" / f"{a.split}.json"
    sample_n, model = a.llm_sample, None
    if a.verify:
        old = json.loads(out_path.read_text(encoding="utf-8"))
        sample_n = old.get("llm_sample", {}).get("per_language", 0)
        model = old.get("llm")  # replay the cassettes of the model the committed numbers came from
    res, rows = run(a.split, a.embedder, a.ner, a.llm, sample_n, model)
    if a.verify:
        diffs = compare(strip_timing(old), strip_timing(res))
        for d in diffs[:40]:
            print("DIFF", d)
        print(f"{out_path}: {'matches' if not diffs else f'{len(diffs)} differences'}")
        return 1 if diffs else 0
    write_json(out_path, res)
    out_path.with_name(out_path.stem + "-docs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    s = res["systems"]
    for k, v in s.items():
        print(f"{k:7s} NER F1 {v['ner']['f1']:.3f}  rel F1 {v['relations']['f1']:.3f}  narr {v['narrative']['accuracy']:.3f}  "
              f"full {v['docs_fully_correct']}/{res['docs']}  heavy {v['share_to_heavy_model']:.2f}  "
              f"{v['_timing']['compute_seconds_per_1000_docs']}s/1000")
    for k, v in res.get("llm_sample", {}).get("systems", {}).items():
        print(f"sample {k:7s} NER F1 {v['ner']['f1']:.3f}  rel F1 {v['relations']['f1']:.3f}  "
              f"full {v['docs_fully_correct']}/{res['llm_sample']['docs']}  heavy {v['share_to_heavy_model']:.2f}")
    print(json.dumps({k: v for k, v in res["components"].items() if k in ("router", "llm")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
