# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Sentence embeddings behind one interface.

``E5Embedder`` runs intfloat/multilingual-e5-small (MIT) on the CPU with mean pooling, the way its model card
prescribes ("query: " / "passage: " prefixes). ``HashEmbedder`` hashes character n-grams of the transliterated
text: no download, deterministic, weak; it keeps unit tests offline and is never used for a published number
unless the result file says so.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from typing import Protocol

import numpy as np

from entitygraph.translit import name_key

E5_MODEL = os.environ.get("ENTITYGRAPH_E5_MODEL", "intfloat/multilingual-e5-small")
E5_REVISION = os.environ.get("ENTITYGRAPH_E5_REVISION", "614241f622f53c4eeff9890bdc4f31cfecc418b3")


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray: ...


class HashEmbedder:
    name = "hash-ngrams-512"
    dim = 512

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            key = f" {name_key(t)} "
            for n in (2, 3, 4):
                for j in range(len(key) - n + 1):
                    h = int.from_bytes(hashlib.blake2b(key[j : j + n].encode(), digest_size=4).digest(), "little")
                    out[i, h % self.dim] += 1.0 if h & 0x80000000 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class E5Embedder:
    name = "multilingual-e5-small"
    dim = 384

    def __init__(self, batch_size: int = 32) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(E5_MODEL, revision=E5_REVISION)
        self.model = AutoModel.from_pretrained(E5_MODEL, revision=E5_REVISION).eval()
        self.batch_size = batch_size
        self._cache: dict[tuple[str, str], np.ndarray] = {}

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if (kind, t) not in self._cache]
        for i in range(0, len(missing), self.batch_size):
            chunk = missing[i : i + self.batch_size]
            batch = self.tok([f"{kind}: {t}" for t in chunk], padding=True, truncation=True, max_length=256,
                             return_tensors="pt")
            with self._torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            emb = self._torch.nn.functional.normalize(emb, dim=-1).numpy()
            for t, e in zip(chunk, emb, strict=True):
                self._cache[(kind, t)] = e
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._cache[(kind, t)] for t in texts]).astype(np.float32)


@lru_cache(maxsize=4)
def get_embedder(name: str | None = None) -> Embedder:
    name = name or os.environ.get("ENTITYGRAPH_EMBEDDER", "e5")
    if name == "hash":
        return HashEmbedder()
    if name == "e5":
        return E5Embedder()
    raise ValueError(f"unknown embedder {name!r}")
