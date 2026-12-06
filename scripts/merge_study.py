# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""How to combine the model's answer with the cheap path: replace, union or fill. Replay only, no model call.

    python scripts/merge_study.py --split dev --sample 8          # choose on the development split
    python scripts/merge_study.py --split holdout2 --sample 8     # then report on a split never looked at

For each strategy: the model on every sampled post, and the router sending only its picks. Writes
evals/results/merge-<split>.json.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

if "--record" in sys.argv:  # call the model where no answer is recorded yet, and record it
    os.environ["ENTITYGRAPH_REPLAY_ONLY"], os.environ["ENTITYGRAPH_LLM_ENABLED"] = "0", "1"
else:
    os.environ.setdefault("ENTITYGRAPH_REPLAY_ONLY", "1")

from entitygraph.cheap import NarrativeMatcher, get_ner  # noqa: E402
from entitygraph.corpus import load_split, ner_predictions, write_json  # noqa: E402
from entitygraph.embed import get_embedder  # noqa: E402
from entitygraph.evals import doc_correct, system_metrics  # noqa: E402
from entitygraph.extract import MERGES, cheap_extract, heavy_or_fallback, merge  # noqa: E402
from entitygraph.llm import LLMClient  # noqa: E402
from entitygraph.paths import EVALS, MODELS  # noqa: E402
from entitygraph.pipeline import load_config  # noqa: E402
from entitygraph.router import Router, signals  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--record", action="store_true", help="call the model for posts with no recorded answer")
    a = ap.parse_args()
    emb, ner = get_embedder(), get_ner()
    cfg = load_config(emb.name)
    router = Router.load(MODELS / f"router-{emb.name}.json")
    docs = load_split(a.split)
    # a post whose exact text is also in another split is skipped: short template posts can repeat across seeds
    # (only for holdout2, the split the result is reported on; dev keeps the sample the model was run on)
    seen = {d["text"] for other in ("dev", "holdout") for d in load_split(other)} if a.split == "holdout2" else set()
    per: Counter[str] = Counter()
    idx, skipped = [], 0
    for i, d in enumerate(docs):
        if d["text"] in seen:
            skipped += 1
            continue
        per[d["lang"]] += 1
        if per[d["lang"]] <= a.sample:
            idx.append(i)
    docs = [docs[i] for i in idx]
    preds_all, _ = ner_predictions(a.split, load_split(a.split), ner)
    preds = [preds_all[i] for i in idx]
    nm = NarrativeMatcher(emb, cfg["narrative_threshold"])
    client = LLMClient(model=a.model)
    vecs = emb.encode([d["text"] for d in docs], kind="query")
    cheap, heavy, routed = [], [], []
    for d, ms, v in zip(docs, preds, vecs, strict=True):
        ex = cheap_extract(d["id"], d["text"], ner, nm, mentions=ms, min_conf=cfg.get("ner_threshold", 0.0))
        cheap.append(ex)
        routed.append(float(router.scores(np.concatenate([v, signals(d["text"], d["lang"], ex)])[None, :])[0]) >= router.threshold)
        heavy.append(heavy_or_fallback(d["id"], d["text"], client, ex))
    missing = sum(1 for h in heavy if h.path != "heavy")
    n = len(docs)

    def metrics(exs: list, mask: list[bool]) -> dict:
        m = system_metrics(docs, exs, mask, [0.0] * n, [(e.tokens_in, e.tokens_out) if k else (0, 0) for e, k in zip(exs, mask, strict=True)])
        return {"ner_f1": m["ner"]["f1"], "relation_p": m["relations"]["precision"], "relation_r": m["relations"]["recall"],
                "relation_f1": m["relations"]["f1"], "narrative": m["narrative"]["accuracy"],
                "fully_right": m["docs_fully_correct"], "share_to_model": m["share_to_heavy_model"]}

    out = {"split": a.split, "docs": n, "per_language": a.sample, "model": a.model, "model_answers_missing": missing,
           "skipped_texts_seen_in_another_split": skipped,
           "routed": sum(routed), "systems": {"cheap": metrics(cheap, [False] * n)}}
    for how in MERGES:
        every = [merge(c, h, how) for c, h in zip(cheap, heavy, strict=True)]
        via_router = [merge(c, h, how) if r else c for c, h, r in zip(cheap, heavy, routed, strict=True)]
        out["systems"][f"model_every_post_{how}"] = metrics(every, [True] * n)
        out["systems"][f"router_{how}"] = metrics(via_router, routed)
        out["systems"][f"router_{how}"]["routed_wrong_made_right"] = sum(
            1 for d, c, x, r in zip(docs, cheap, via_router, routed, strict=True) if r and not doc_correct(d, c) and doc_correct(d, x))
        out["systems"][f"router_{how}"]["routed_right_made_wrong"] = sum(
            1 for d, c, x, r in zip(docs, cheap, via_router, routed, strict=True) if r and doc_correct(d, c) and not doc_correct(d, x))
    path = EVALS / "results" / f"merge-{a.split}.json"
    write_json(path, out)
    print(f"{a.split}: {n} posts, routed {sum(routed)}, model answers missing {missing}")
    print(f"{'system':28s} {'NER':>6s} {'rel P':>6s} {'rel R':>6s} {'rel F1':>6s} {'narr':>6s} {'full':>5s} {'share':>6s}")
    for k, v in out["systems"].items():
        print(f"{k:28s} {v['ner_f1']:6.3f} {v['relation_p']:6.3f} {v['relation_r']:6.3f} {v['relation_f1']:6.3f} "
              f"{v['narrative']:6.3f} {v['fully_right']:5d} {v['share_to_model']:6.2f}"
              + (f"  +{v['routed_wrong_made_right']}/-{v['routed_right_made_wrong']}" if "routed_wrong_made_right" in v else ""))
    print("->", path)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
