# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Loading splits and caching the cheap NER predictions (the slowest cheap step) per split and model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from entitygraph.cheap import NER
from entitygraph.ontology import Mention
from entitygraph.paths import DATA, EVALS


def load_split(split: str) -> list[dict[str, Any]]:
    path = DATA / "synth" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def ner_predictions(split: str, docs: list[dict[str, Any]], ner: NER, refresh: bool = False) -> tuple[list[list[Mention]], list[float]]:
    """Predictions and per-document milliseconds; cached in evals/cache so evals re-run quickly."""
    import time

    path = EVALS / "cache" / f"ner-{ner.name}-{split}.jsonl"
    if path.exists() and not refresh:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if [r["id"] for r in rows] == [d["id"] for d in docs]:
            return [[Mention(**m) for m in r["mentions"]] for r in rows], [r["ms"] for r in rows]
    out, times, rows = [], [], []
    for d in docs:
        t0 = time.perf_counter()
        ms = ner.predict([d["text"]])[0]
        dt = (time.perf_counter() - t0) * 1000
        out.append(ms)
        times.append(dt)
        rows.append({"id": d["id"], "ms": round(dt, 2), "mentions": [m.model_dump() for m in ms]})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return out, times


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
