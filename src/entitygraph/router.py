# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The router: a small PyTorch classifier that decides whether a document needs the heavy model.

Input: the document's e5 embedding plus fourteen signals of the cheap path (how many mentions, how sure,
how many relations it read, entities left without a relation, capitalised words nobody tagged, sentences,
script, language). Target, on the development split only: the cheap path got the document wrong (any
mention or relation differs from the gold). A two-layer MLP is trained with class weights; the threshold
is then chosen on a validation fold of the development split for a target recall of "needs heavy", and
frozen with the weights. The holdout split never sees training or threshold choice.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from entitygraph.ontology import LANGS, Extraction, sentence_spans

N_SIGNALS = 9 + len(LANGS)


def signals(text: str, lang: str, ex: Extraction) -> np.ndarray:
    ms = ex.mentions
    conf = [m.confidence for m in ms] or [0.0]
    in_rel = {r.head for r in ex.relations} | {r.tail for r in ex.relations}
    covered = np.zeros(len(text), dtype=bool)
    for m in ms:
        covered[m.start : m.end] = True
    caps = [m for m in re.finditer(r"(?<!^)(?<![.!?] )\b[A-ZА-ЯІЇЄҐ][\wʼ’-]+", text) if not covered[m.start()]]
    v = [
        len(ms) / 5, min(conf), float(np.mean(conf)), len(ex.relations) / 4, (len(ms) - len(in_rel)) / 4,
        len(caps) / 5, len(sentence_spans(text)) / 3, len(text) / 300,
        sum(1 for m in ms if m.type == "Event") / 2,
    ]
    v += [1.0 if lang == lg else 0.0 for lg in LANGS]
    return np.array(v, dtype=np.float32)


@dataclass
class Router:
    weights: dict
    threshold: float
    emb_dim: int
    meta: dict

    def _model(self):  # noqa: ANN202
        import torch

        net = build_net(self.emb_dim + N_SIGNALS)
        net.load_state_dict({k: torch.tensor(v) for k, v in self.weights.items()})
        net.eval()
        return net

    def scores(self, feats: np.ndarray) -> np.ndarray:
        import torch

        if not hasattr(self, "_net"):
            self._net = self._model()
        with torch.inference_mode():
            return torch.sigmoid(self._net(torch.from_numpy(feats.astype(np.float32)))).squeeze(-1).numpy()

    def route(self, feats: np.ndarray) -> np.ndarray:
        return self.scores(feats) >= self.threshold

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"threshold": self.threshold, "emb_dim": self.emb_dim, "meta": self.meta,
                                    "weights": {k: np.asarray(v).round(6).tolist() for k, v in self.weights.items()}}),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Router:
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls({k: np.array(v, dtype=np.float32) for k, v in d["weights"].items()}, d["threshold"], d["emb_dim"], d["meta"])


def build_net(n_in: int):  # noqa: ANN201
    import torch

    return torch.nn.Sequential(torch.nn.Linear(n_in, 32), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(32, 1))


def train(x: np.ndarray, y: np.ndarray, emb_dim: int, seed: int = 0, target_recall: float = 0.9,
          epochs: int = 300) -> Router:
    """Train on 80% of the development split, choose the threshold on the other 20%, refit on all of it."""
    import torch

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    cut = int(len(y) * 0.8)
    tr, va = order[:cut], order[cut:]

    def fit(idx: np.ndarray) -> torch.nn.Module:
        torch.manual_seed(seed)
        net = build_net(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        xt, yt = torch.from_numpy(x[idx]), torch.from_numpy(y[idx].astype(np.float32))
        pos = max(1.0, float(yt.sum()))
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(yt) - pos) / pos))
        for _ in range(epochs):
            net.train()
            opt.zero_grad()
            loss = loss_fn(net(xt).squeeze(-1), yt)
            loss.backward()
            opt.step()
        net.eval()
        return net

    net = fit(tr)
    with torch.inference_mode():
        sv = torch.sigmoid(net(torch.from_numpy(x[va]))).squeeze(-1).numpy()
    yv = y[va].astype(bool)
    threshold = 0.5
    for th in np.linspace(0.95, 0.05, 91):
        if yv.sum() and (sv[yv] >= th).mean() >= target_recall:
            threshold = float(th)
            break
    val = {"n": int(len(va)), "positives": int(yv.sum()), "recall": float((sv[yv] >= threshold).mean()) if yv.sum() else None,
           "routed": float((sv >= threshold).mean())}
    final = fit(np.arange(len(y)))
    weights = {k: v.detach().numpy() for k, v in final.state_dict().items()}
    meta = {"seed": seed, "epochs": epochs, "target_recall": target_recall, "train_n": int(len(y)),
            "train_positives": int(y.sum()), "validation": val}
    return Router(weights, threshold, emb_dim, meta)
