# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The heavy path: one place that talks to a language model and returns schema-valid extractions.

The model is served by Ollama (local, free; default ``qwen2.5:1.5b``, Apache-2.0) with its structured-output
mode, so decoding is constrained by the JSON schema. The answer is still checked here (every entity must be a
verbatim substring, every relation type-compatible with the ontology); a failed check is sent back to the
model with the reason, up to ``MAX_ATTEMPTS`` times. Transport errors are retried with exponential backoff and
jitter; a token bucket and a semaphore cap request rate and concurrency.

Every exchange is kept in a cassette (``evals/cassettes``) keyed by model, prompt version and request: evals
re-run offline and for free, and with ``ENTITYGRAPH_REPLAY_ONLY=1`` (CI) a request that is not in a cassette
raises instead of calling anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from entitygraph.ontology import ENTITY_TYPES, NARRATIVES, RELATIONS
from entitygraph.paths import EVALS

MODEL = os.environ.get("ENTITYGRAPH_LLM_MODEL", "qwen2.5:1.5b")
OLLAMA_URL = os.environ.get("ENTITYGRAPH_OLLAMA_URL", "http://localhost:11446")
CASSETTES = Path(os.environ.get("ENTITYGRAPH_CASSETTES", EVALS / "cassettes"))
PROMPT_VERSION = "extract-v5"
MAX_ATTEMPTS = 2
RETRY_TEMPERATURE = 0.4  # a retry at temperature 0 returns the same answer; seeded, so still reproducible
# Reference price to show what the same tokens would cost on a hosted model (USD per million tokens, in/out).
# Source: the first-party list price of claude-haiku-5-5 as recorded in this author's cai-lens (Nov 2026).
# The local model itself costs 0 USD per call; electricity is not counted.
REFERENCE_PRICE = (0.10, 0.50)
REFERENCE_MODEL = "claude-haiku-5-5"


def replay_only() -> bool:
    return os.environ.get("ENTITYGRAPH_REPLAY_ONLY", "0") == "1"


def _record(path: Path, rec: dict[str, Any]) -> dict[str, Any]:
    """Write a cassette once and never overwrite it. If another process recorded the same request first, its
    answer wins and is returned, so that what this process does is exactly what a replay of the files will do
    (a model on a CPU does not give the same tokens twice, even with a seed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        os.link(tmp, path)  # atomic, and fails if the file exists
    except FileExistsError:
        return json.loads(path.read_text(encoding="utf-8"))
    finally:
        tmp.unlink(missing_ok=True)
    return rec


def llm_enabled() -> bool:
    return os.environ.get("ENTITYGRAPH_LLM_ENABLED", "1") == "1"


class LLMUnavailable(RuntimeError):
    """No server, or a cassette miss in replay mode. ``spent`` = tokens in, tokens out, ms already used."""

    def __init__(self, msg: str, spent: tuple[int, int, float] = (0, 0, 0.0)) -> None:
        super().__init__(msg)
        self.spent = spent


SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "type": {"type": "string", "enum": list(ENTITY_TYPES)}},
                "required": ["text", "type"],
                "additionalProperties": False,
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "head": {"type": "string"},
                    "type": {"type": "string", "enum": sorted(RELATIONS)},
                    "tail": {"type": "string"},
                },
                "required": ["head", "type", "tail"],
                "additionalProperties": False,
            },
        },
        "narrative": {"type": "string", "enum": ["none", *sorted(NARRATIVES)]},
    },
    "required": ["entities", "relations", "narrative"],
    "additionalProperties": False,
}

SYSTEM = (
    "You extract a knowledge graph from short social-media posts in Ukrainian, Russian, English, Italian or "
    "Polish. Return JSON only.\n"
    "entities: go through every sentence and list every mention of a Person, Org (organisation, company, agency, "
    "mission, power plant), Location (city, country, region, sea, river) or Event (named event, disaster, initiative, "
    "conference, tournament). Copy each one character for character as it stands in the post, with the same ending: "
    "if the post says \"у Києві\", write \"Києві\", not \"Київ\"; if it says \"w Krakowie\", write \"Krakowie\". "
    "Do not translate and do not put a word in its dictionary form.\n"
    "relations: head and tail are the text of an entity exactly as you listed it. Types:\n"
    "  LOCATED_IN: Org or Event -> Location where it works or happens\n"
    "  AFFILIATED_WITH: Person -> Org they work for or represent\n"
    "  INVOLVED_IN: Person or Org -> Event they take part in or report on\n"
    "  FUNDS: Org -> Org or Location it lends to, pays for or finances\n"
    "Only relations a sentence of the post states.\n"
    "narrative: none, unless a sentence of the post repeats one of these claims:\n"
    + "\n".join(f"  {k}: {v}" for k, v in sorted(NARRATIVES.items()))
)


class TokenBucket:
    def __init__(self, rate_per_s: float, burst: int) -> None:
        self.rate, self.capacity = rate_per_s, burst
        self.tokens, self.updated = float(burst), time.monotonic()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                wait = (1 - self.tokens) / self.rate
            time.sleep(wait)


@dataclass
class LLMResult:
    data: dict[str, Any]
    tokens_in: int
    tokens_out: int
    attempts: int
    ms: float
    cached: bool
    errors: list[str]
    salvaged: bool = False


def salvage(text: str, data: Any) -> dict[str, Any]:
    """Keep only the valid parts of an answer that never passed: verbatim entities, well-typed relations."""
    if not isinstance(data, dict):
        return {"entities": [], "relations": [], "narrative": "none"}
    ents_in = data.get("entities") if isinstance(data.get("entities"), list) else []
    keep: dict[int, int] = {}
    ents: list[dict[str, str]] = []
    for i, e in enumerate(ents_in):
        if isinstance(e, dict) and e.get("type") in ENTITY_TYPES and isinstance(e.get("text"), str)                 and e["text"].strip() and e["text"] in text:
            keep[i] = len(ents)
            ents.append({"text": e["text"], "type": e["type"]})
    rels = []
    for r in data.get("relations") if isinstance(data.get("relations"), list) else []:
        if isinstance(r, dict) and r.get("type") in RELATIONS and r.get("head") in keep and r.get("tail") in keep                 and r["head"] != r["tail"]:
            h, t = keep[r["head"]], keep[r["tail"]]
            heads, tails = RELATIONS[r["type"]]
            if ents[h]["type"] in heads and ents[t]["type"] in tails:
                rels.append({"head": h, "type": r["type"], "tail": t})
    narrative = data.get("narrative") if data.get("narrative") in ("none", *NARRATIVES) else "none"
    return {"entities": ents, "relations": rels, "narrative": narrative}


def to_indexes(data: Any) -> list[str]:
    """Relations name their ends by entity text (easier for a small model than indexes); turn them into indexes.

    Integer ends are kept as they are. Returns the names that match no listed entity, as problems."""
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list) or not isinstance(data.get("relations"), list):
        return []
    index: dict[str, int] = {}
    for i, e in enumerate(data["entities"]):
        if isinstance(e, dict) and isinstance(e.get("text"), str):
            index.setdefault(e["text"], i)
            index.setdefault(e["text"].strip().casefold(), i)
    errs = []
    for j, r in enumerate(data["relations"]):
        if not isinstance(r, dict):
            continue
        for end in ("head", "tail"):
            v = r.get(end)
            if isinstance(v, str):
                i = index.get(v, index.get(v.strip().casefold()))
                if i is None:
                    errs.append(f"relation {j} {end} {v!r} is not the text of any entity in your list")
                    r[end] = -1
                else:
                    r[end] = i
    return errs


def allowed(head_type: Any, tail_type: Any) -> list[str]:
    return [k for k, (hs, ts) in RELATIONS.items() if head_type in hs and tail_type in ts]


def repair(data: Any) -> int:
    """Deterministic fixes that need no second call; returns how many relations were changed.

    A relation written backwards (Location FUNDS Org) is flipped when the flipped one is valid. A relation of a
    type its two ends cannot have is given the only type they can have, if there is exactly one (Org -> Org can
    only be FUNDS); Org -> Location stays ambiguous (LOCATED_IN or FUNDS) and goes back to the model."""
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list) or not isinstance(data.get("relations"), list):
        return 0
    ents, n = data["entities"], 0
    for r in data["relations"]:
        if not isinstance(r, dict) or r.get("type") not in RELATIONS:
            continue
        h, t = r.get("head"), r.get("tail")
        if not (isinstance(h, int) and isinstance(t, int) and 0 <= h < len(ents) and 0 <= t < len(ents)):
            continue
        if not (isinstance(ents[h], dict) and isinstance(ents[t], dict)):
            continue
        th, tt = ents[h].get("type"), ents[t].get("type")
        forward = allowed(th, tt)
        if r["type"] in forward:
            continue
        if r["type"] in allowed(tt, th):
            r["head"], r["tail"] = t, h
            n += 1
        elif len(forward) == 1:
            r["type"] = forward[0]
            n += 1
    return n


def validate(text: str, data: dict[str, Any]) -> list[str]:
    """Problems with an answer, in words the model can act on. Empty list = valid."""
    errs: list[str] = []
    ents = data.get("entities")
    rels = data.get("relations")
    if not isinstance(ents, list) or not isinstance(rels, list) or data.get("narrative") not in ("none", *NARRATIVES):
        return ["the answer must have entities (list), relations (list) and narrative (one of the listed values)"]
    for i, e in enumerate(ents):
        if not isinstance(e, dict) or e.get("type") not in ENTITY_TYPES or not isinstance(e.get("text"), str):
            errs.append(f"entity {i} is malformed")
        elif not e["text"].strip() or e["text"] not in text:
            errs.append(f"entity {i} {e['text']!r} is not written in the post exactly like that; copy it verbatim")
    for j, r in enumerate(rels):
        if not isinstance(r, dict) or r.get("type") not in RELATIONS:
            errs.append(f"relation {j} is malformed")
            continue
        h, t = r.get("head"), r.get("tail")
        if not (isinstance(h, int) and isinstance(t, int) and 0 <= h < len(ents) and 0 <= t < len(ents)) or h == t:
            errs.append(f"relation {j} points at entity indexes that do not exist")
            continue
        heads, tails = RELATIONS[r["type"]]
        if ents[h].get("type") not in heads or ents[t].get("type") not in tails:
            errs.append(f"relation {j} {r['type']} cannot go from {ents[h].get('type')} to {ents[t].get('type')}")
    return errs


def user_message(text: str, hints: list[tuple[str, str]] | None) -> str:
    if not hints:
        return text
    found = "; ".join(f"{json.dumps(t, ensure_ascii=False)} {ty}" for t, ty in hints)
    return f"{text}\n\nA tagger found these candidates (it can be wrong or miss some): {found}"


class LLMClient:
    def __init__(self, model: str = MODEL, url: str = OLLAMA_URL, rate_per_s: float = 4.0, concurrency: int = 2,
                 timeout_s: float = 300.0) -> None:
        self.model, self.url, self.timeout_s = model, url, timeout_s
        self.bucket = TokenBucket(rate_per_s, burst=concurrency)
        self.sem = threading.Semaphore(concurrency)

    # -- cassette ----------------------------------------------------------------------------------------
    def _key(self, messages: list[dict[str, str]]) -> str:
        blob = json.dumps({"model": self.model, "v": PROMPT_VERSION, "messages": messages}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]

    def _cassette(self, key: str) -> Path:
        return CASSETTES / self.model.replace(":", "_").replace("/", "_") / f"{key}.json"

    def _chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> tuple[dict[str, Any], bool]:
        path = self._cassette(self._key(messages))
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), True
        if replay_only():
            raise LLMUnavailable(f"replay only and no cassette {path.name}")
        if not llm_enabled():
            raise LLMUnavailable("the model is switched off (ENTITYGRAPH_LLM_ENABLED=0)")
        options: dict[str, Any] = {"temperature": temperature, "seed": 7, "num_ctx": 3072, "num_predict": 512}
        if os.environ.get("ENTITYGRAPH_LLM_THREADS"):  # default: Ollama's own choice; pinning every core stalls a shared machine
            options["num_thread"] = int(os.environ["ENTITYGRAPH_LLM_THREADS"])
        body = {"model": self.model, "messages": messages, "stream": False, "format": SCHEMA, "options": options,
                "keep_alive": os.environ.get("ENTITYGRAPH_LLM_KEEP_ALIVE", "5m")}
        delay = 1.0
        for attempt in range(5):
            self.bucket.acquire()
            try:
                with self.sem:
                    t0 = time.perf_counter()
                    r = httpx.post(f"{self.url}/api/chat", json=body, timeout=self.timeout_s)
                    ms = (time.perf_counter() - t0) * 1000
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"status {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                resp = r.json()
                rec = {"request": {"model": self.model, "prompt_version": PROMPT_VERSION, "messages": messages},
                       "content": resp["message"]["content"], "tokens_in": resp.get("prompt_eval_count", 0),
                       "tokens_out": resp.get("eval_count", 0), "ms": round(ms, 1)}
                return _record(path, rec), False
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                if attempt == 4:
                    raise LLMUnavailable(f"model server: {e}") from e
                time.sleep(delay + random.random() * delay / 2)
                delay *= 2
        raise LLMUnavailable("unreachable")

    def extract(self, text: str, hints: list[tuple[str, str]] | None = None) -> LLMResult:
        """``hints``: (text, type) candidates from the cheap tagger. The model may keep, fix, drop or add to them."""
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(text, hints)}]
        tin = tout = 0
        ms = 0.0
        errors: list[str] = []
        all_cached = True
        data: Any = {}
        previous: set[str] = set()
        attempt = 0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                rec, cached = self._chat(messages, temperature=0.0 if attempt == 1 else RETRY_TEMPERATURE)
            except LLMUnavailable as e:
                raise LLMUnavailable(str(e), (tin, tout, ms)) from e
            all_cached &= cached
            tin, tout, ms = tin + rec["tokens_in"], tout + rec["tokens_out"], ms + rec["ms"]
            try:
                data = json.loads(rec["content"])
                unnamed = to_indexes(data)
                repair(data)
                problems = validate(text, data)
                named_wrong = {int(u.split()[1]) for u in unnamed}  # "relation <j> ..." already explained above
                problems = unnamed + [p for p in problems
                                      if not (p.startswith("relation ") and int(p.split()[1]) in named_wrong)]
            except json.JSONDecodeError as e:
                data, problems = {}, [f"not valid JSON: {e.msg}"]
            if not problems:
                return LLMResult(data, tin, tout, attempt, ms, all_cached, errors)
            errors.extend(problems)
            if rec["content"] in previous:  # the model gave the same answer again: asking more is wasted time
                break
            previous.add(rec["content"])
            messages = [*messages, {"role": "assistant", "content": rec["content"]},
                        {"role": "user", "content": "Your answer has problems:\n- " + "\n- ".join(problems[:8])
                         + "\nReturn the corrected JSON for the same post."}]
        return LLMResult(salvage(text, data), tin, tout, attempt, ms, all_cached, errors, salvaged=True)


def reference_cost_usd(tokens_in: int, tokens_out: int) -> float:
    return round(tokens_in / 1e6 * REFERENCE_PRICE[0] + tokens_out / 1e6 * REFERENCE_PRICE[1], 6)
