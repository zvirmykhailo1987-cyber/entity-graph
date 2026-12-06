# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""One document through the whole chain: dedup -> cheap extraction -> router -> (heavy) -> link -> resolve -> graph.

Used by the Celery worker, the CLI and the end-to-end check. Each step's time is recorded; the cost is the
local model's (0 USD) plus, for comparison, what the same tokens would cost at the reference hosted price.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from entitygraph.cheap import NarrativeMatcher, get_ner
from entitygraph.embed import Embedder, get_embedder
from entitygraph.extract import cheap_extract, heavy_or_fallback, merge
from entitygraph.graph import DocWrite, GraphStore
from entitygraph.link import Linker, load_kb
from entitygraph.llm import LLMClient, llm_enabled, reference_cost_usd
from entitygraph.ontology import Document, Extraction, sentence_of
from entitygraph.paths import MODELS
from entitygraph.resolve import pair_score
from entitygraph.router import Router, signals
from entitygraph.translit import block_keys, skeleton


def load_config(embedder_name: str) -> dict[str, Any]:
    path = MODELS / f"config-{embedder_name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"narrative_threshold": 0.83, "dedup_threshold": 0.95, "link_threshold": 0.55, "resolve_threshold": 0.8,
            "aliases": {}}


class DedupIndex:
    """Near-duplicate posts by cosine of document embeddings. In memory; the service keeps it in Redis."""

    def __init__(self, threshold: float, redis_url: str | None = None) -> None:
        self.threshold = threshold
        self.ids: list[str] = []
        self.vecs: list[np.ndarray] = []
        self.redis = None
        if redis_url:
            import redis

            self.redis = redis.Redis.from_url(redis_url)

    def _load(self) -> tuple[list[str], np.ndarray | None]:
        if self.redis is None:
            return self.ids, np.stack(self.vecs) if self.vecs else None
        raw = self.redis.hgetall("entitygraph:dedup")
        ids = [k.decode() for k in raw]
        return ids, np.stack([np.frombuffer(v, dtype=np.float32) for v in raw.values()]) if raw else None

    def nearest(self, vec: np.ndarray, exclude: str | None = None) -> tuple[str | None, float]:
        ids, mat = self._load()
        if mat is None:
            return None, 0.0
        sims = mat @ vec
        for i in np.argsort(-sims):
            if ids[i] != exclude:
                return ids[i], float(sims[i])
        return None, 0.0

    def add(self, doc_id: str, vec: np.ndarray) -> None:
        if self.redis is not None:
            self.redis.hset("entitygraph:dedup", doc_id, vec.astype(np.float32).tobytes())
        elif doc_id not in self.ids:
            self.ids.append(doc_id)
            self.vecs.append(vec.astype(np.float32))


@dataclass
class Result:
    doc_id: str
    path: str
    duplicate_of: str | None
    router_score: float | None
    entities: list[dict[str, Any]] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    narrative: str | None = None
    ms: dict[str, float] = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    reference_cost_usd: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class Pipeline:
    def __init__(self, store: GraphStore, embedder: Embedder | None = None, ner_name: str | None = None,
                 router: Router | None = None, llm: LLMClient | None = None, config: dict[str, Any] | None = None,
                 redis_url: str | None = None, mode: str = "routed") -> None:
        self.embedder = embedder or get_embedder()
        self.cfg = config or load_config(self.embedder.name)
        self.store = store
        self.ner = get_ner(ner_name)
        self.narratives = NarrativeMatcher(self.embedder, self.cfg["narrative_threshold"])
        router_file = MODELS / f"router-{self.embedder.name}.json"
        self.router = router or (Router.load(router_file) if router_file.exists() else None)
        self.llm = llm or LLMClient()
        self.linker = Linker(load_kb(), self.embedder, self.cfg["link_threshold"], self.cfg.get("aliases"))
        self.dedup = DedupIndex(self.cfg["dedup_threshold"], redis_url)
        self.mode = mode  # routed | cheap | heavy
        # how a model answer is combined with the cheap path; "fill" was chosen on the development split
        self.merge = os.environ.get("ENTITYGRAPH_MERGE", "fill")

    def extract(self, doc: Document) -> tuple[Extraction, float | None, dict[str, float]]:
        t0 = time.perf_counter()
        cheap = cheap_extract(doc.id, doc.text, self.ner, self.narratives, min_conf=self.cfg.get("ner_threshold", 0.0))
        score = None
        go_heavy = self.mode == "heavy"
        if self.mode == "routed" and self.router is not None:
            emb = self.embedder.encode([doc.text], kind="query")[0]
            feats = np.concatenate([emb, signals(doc.text, doc.lang, cheap)])[None, :]
            score = float(self.router.scores(feats)[0])
            go_heavy = score >= self.router.threshold
        t1 = time.perf_counter()
        if go_heavy and not llm_enabled():  # the router asked for the model, and the model is switched off
            ex, go_heavy = cheap.model_copy(update={"path": "cheap_model_off"}), False
        else:
            ex = merge(cheap, heavy_or_fallback(doc.id, doc.text, self.llm, cheap), self.merge) if go_heavy else cheap
        return ex, score, {"cheap_and_router": (t1 - t0) * 1000, "heavy": (time.perf_counter() - t1) * 1000 if go_heavy else 0.0}

    def resolve_mention(self, text: str, etype: str, qid: str | None, local: dict[str, str]) -> str:
        if qid:
            return f"wd:{qid}"
        sk = skeleton(text)
        if (etype, sk) in local:
            return local[(etype, sk)]
        keys = sorted(block_keys(text))
        best, best_score = None, 0.0
        cands = self.store.entities_by_keys(etype, keys) + [
            {"id": v, "names": [n]} for (t, n), v in local.items() if t == etype]
        if cands:
            q = self.embedder.encode([text], kind="query")[0]
            for c in cands:
                for n in c["names"]:
                    s = pair_score(text, n, q, self.embedder.encode([n], kind="query")[0])
                    if s > best_score:
                        best, best_score = c["id"], s
        eid = best if best and best_score >= self.cfg["resolve_threshold"] else \
            f"nil:{etype.lower()}:{hashlib.sha1(f'{etype}|{sk}'.encode()).hexdigest()[:10]}"
        local[(etype, sk)] = eid
        return eid

    def process(self, doc: Document) -> Result:
        t0 = time.perf_counter()
        vec = self.embedder.encode([doc.text], kind="query")[0]
        dup, sim = self.dedup.nearest(vec, exclude=doc.id)
        duplicate_of = dup if dup and sim >= self.cfg["dedup_threshold"] else None
        t_dedup = (time.perf_counter() - t0) * 1000
        ex, score, ms = self.extract(doc)
        t1 = time.perf_counter()
        local: dict[str, str] = {}
        ents: dict[str, dict[str, Any]] = {}
        mention_rows, ids = [], []
        for m in ex.mentions:
            s, e = sentence_of(doc.text, m.start)
            qid, _ = self.linker.link(m.text, m.type, doc.text[s:e])
            eid = self.resolve_mention(m.text, m.type, qid, local)
            ids.append(eid)
            name = self.linker.kb[qid].names[0] if qid else m.text
            ents.setdefault(eid, {"id": eid, "type": m.type, "name": name, "qid": qid, "keys": sorted(block_keys(m.text))})
            mention_rows.append({"entity_id": eid, "start": m.start, "end": m.end, "text": m.text, "confidence": m.confidence})
        rels = [{"head_id": ids[r.head], "type": r.type, "tail_id": ids[r.tail], "sentence": r.sentence}
                for r in ex.relations if ids[r.head] != ids[r.tail]]
        t2 = time.perf_counter()
        self.store.write(DocWrite(doc.id, doc.lang, doc.sha256, doc.text, doc.source, ex.path, ex.narrative,
                                  duplicate_of, list(ents.values()), mention_rows, rels))
        self.dedup.add(doc.id, vec)
        t3 = time.perf_counter()
        return Result(doc.id, ex.path, duplicate_of, score, list(ents.values()), rels, ex.narrative,
                      {"dedup": t_dedup, **ms, "link_resolve": (t2 - t1) * 1000, "graph": (t3 - t2) * 1000,
                       "llm_model_ms": ex.ms.get("llm", 0.0)},
                      ex.tokens_in, ex.tokens_out, 0.0, reference_cost_usd(ex.tokens_in, ex.tokens_out))


def doc_id_for(text: str, source: str = "api") -> str:
    """Idempotency: the same text from the same source is the same document."""
    return f"{source}-{hashlib.sha256((source + '|' + ' '.join(text.split())).encode('utf-8')).hexdigest()[:16]}"


def env_mode() -> str:
    return os.environ.get("ENTITYGRAPH_MODE", "routed")
