# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""HTTP ingest and query.

POST /documents        accept a post, queue it, return 202 with the document id (idempotent: same text, same id);
                       ``lang`` may be left out and is then detected, or refused when the text gives too little to go on
GET  /documents/{id}   task state and, when done, what was extracted
POST /query            GraphRAG: connections of the entities in a question, each with its source sentence, phrased in
                       the language of the question
GET  /healthz          the process answers (liveness)
GET  /readyz           Redis and Neo4j answer and the query models are loaded (readiness)
GET  /metrics          Prometheus

Rate limit: a token bucket per client address, kept in Redis so that several API replicas share it. Behind a reverse
proxy set ENTITYGRAPH_TRUST_PROXY=1: the address is then the last X-Forwarded-For entry, the one the proxy wrote.

ENTITYGRAPH_QUERY_ON=worker: /query runs as a Celery task on a worker, which has the models loaded anyway, so this
process loads none (about 2.5 GB less on a small server); the default, api, answers in this process.
"""

from __future__ import annotations

import os
import threading
import time
import unicodedata
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from entitygraph import metrics as M
from entitygraph.langid import detect
from entitygraph.ontology import LANGS
from entitygraph.pipeline import doc_id_for

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
RATE = float(os.environ.get("ENTITYGRAPH_RATE_PER_S", "5"))
BURST = int(os.environ.get("ENTITYGRAPH_RATE_BURST", "20"))
MAX_CHARS = 5000
MIN_LANG_CONFIDENCE = 0.5
WARM_UP = os.environ.get("ENTITYGRAPH_WARM_UP", "1") == "1"
QUERY_ON = os.environ.get("ENTITYGRAPH_QUERY_ON", "api")  # api | worker
QUERY_TIMEOUT_S = float(os.environ.get("ENTITYGRAPH_QUERY_TIMEOUT", "60"))
TRUST_PROXY = os.environ.get("ENTITYGRAPH_TRUST_PROXY", "0") == "1"


@asynccontextmanager
async def lifespan(_: FastAPI) -> Any:
    if QUERY_ON == "worker":
        app.state.warm = True  # no model in this process: the workers have them
    elif WARM_UP:  # load the query models in the background, so that /readyz turns true only when a query is fast
        threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="entity-graph", version="0.2.0", lifespan=lifespan)

_BUCKET = """
local key, rate, burst, now = KEYS[1], tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
local t = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(t[1]) or burst
local ts = tonumber(t[2]) or now
tokens = math.min(burst, tokens + (now - ts) * rate)
local ok = 0
if tokens >= 1 then tokens = tokens - 1 ok = 1 end
redis.call('HSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, 3600)
return ok
"""


def _redis() -> Any:
    import redis

    if not hasattr(app.state, "redis"):
        app.state.redis = redis.Redis.from_url(REDIS_URL)
        app.state.bucket = app.state.redis.register_script(_BUCKET)
    return app.state.redis


@app.middleware("http")
async def rate_limit(request: Request, call_next: Any) -> Response:
    if request.url.path in ("/healthz", "/readyz", "/metrics"):
        return await call_next(request)
    client = client_address(request)
    try:
        _redis()
        allowed = app.state.bucket(keys=[f"entitygraph:rl:{client}"], args=[RATE, BURST, time.time()])
    except Exception:
        allowed = 1  # fail open: the limiter protects capacity, it is not an access control
    if not allowed:
        M.RATE_LIMITED.inc()
        return JSONResponse({"detail": "rate limit exceeded"}, status_code=429, headers={"Retry-After": "1"})
    return await call_next(request)


def client_address(request: Request) -> str:
    """Who to rate-limit. Behind a trusted proxy the socket peer is the proxy itself, so every visitor would share
    one bucket; the proxy appends the real peer as the last X-Forwarded-For entry (earlier entries are the client's
    to forge, so they are ignored)."""
    if TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for", "")
        last = fwd.rsplit(",", 1)[-1].strip()
        if last:
            return last
    return request.client.host if request.client else "unknown"


def clean_text(text: str) -> str:
    """NFC, no control characters but newline and tab, no surrounding blanks."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    return text.strip()


class DocIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    lang: str | None = Field(default=None, pattern="^(" + "|".join(LANGS) + ")$")
    source: str = Field(default="api", pattern=r"^[a-z0-9_.-]{1,40}$")

    @field_validator("text")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = clean_text(v)
        if not v:
            raise ValueError("text is empty once blanks and control characters are removed")
        return v


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    hops: int = Field(default=2, ge=1, le=3)
    lang: str | None = Field(default=None, pattern="^(" + "|".join(LANGS) + ")$")

    @field_validator("question")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = clean_text(v)
        if len(v) < 3:
            raise ValueError("question too short")
        return v


async def unavailable(request: Request, exc: Exception) -> JSONResponse:
    """A dependency that is down is a 503 the client can retry, not a 500.

    Registered per exception class, not for ``Exception``: Starlette runs an ``Exception`` handler in its outermost
    middleware and then raises again, so uvicorn drops the keep-alive connection and the client's next request on it
    fails with "server disconnected". Handlers for specific classes answer and stop there.
    """
    M.DEPENDENCY_DOWN.labels(type(exc).__name__).inc()
    return JSONResponse({"detail": "a backing service is unavailable, retry later"}, status_code=503,
                        headers={"Retry-After": "5"})


def _register_unavailable() -> None:
    from neo4j.exceptions import ServiceUnavailable, SessionExpired
    from redis.exceptions import RedisError

    for cls in (RedisError, ServiceUnavailable, SessionExpired, ConnectionError):
        app.add_exception_handler(cls, unavailable)


_register_unavailable()


@app.exception_handler(Exception)
async def internal(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": "internal error"}, status_code=500)


@app.post("/documents", status_code=202)
def ingest(doc: DocIn) -> dict[str, Any]:
    from entitygraph.worker import process_document

    lang, how = doc.lang, "given"
    if lang is None:
        lang, conf = detect(doc.text)
        if lang is None or conf < MIN_LANG_CONFIDENCE:
            raise HTTPException(422, "could not tell the language of the text; pass lang (one of " + ", ".join(LANGS) + ")")
        how = "detected"
    doc_id = doc_id_for(doc.text, doc.source)
    r = _redis()
    # idempotency: the first request for a text queues it; repeats get the same id and task
    task_key = f"entitygraph:task:{doc_id}"
    if r.set(task_key, "pending", nx=True, ex=86400):
        try:
            task = process_document.apply_async(
                args=[{"id": doc_id, "lang": lang, "text": doc.text, "source": doc.source}], task_id=doc_id)
        except Exception as e:  # broker down: forget the claim so that a retry of the request can queue it
            r.delete(task_key)
            raise HTTPException(503, "queue unavailable, retry later") from e
        r.set(task_key, task.id, ex=86400)
        M.DOCS_INGESTED.labels("queued").inc()
        return {"id": doc_id, "status": "queued", "lang": lang, "lang_from": how}
    M.DOCS_INGESTED.labels("repeat").inc()
    return {"id": doc_id, "status": "already_received", "lang": lang, "lang_from": how}


@app.get("/documents/{doc_id}")
def status(doc_id: str) -> dict[str, Any]:
    from celery.result import AsyncResult

    from entitygraph.worker import app as celery_app

    if not _redis().exists(f"entitygraph:task:{doc_id}"):
        raise HTTPException(404, "unknown document")
    res = AsyncResult(doc_id, app=celery_app)
    out: dict[str, Any] = {"id": doc_id, "state": res.state}
    if res.successful():
        out["result"] = res.result
    elif res.failed():
        out["error"] = str(res.result)
    return out


@app.post("/query")
def query(q: QueryIn) -> dict[str, Any]:
    lang = q.lang or detect(q.question)[0] or "en"
    if QUERY_ON == "worker":
        return {"question": q.question, "lang": lang, **_query_on_worker(q.question, q.hops, lang)}
    from entitygraph.graphrag import answer_question

    try:
        store, linker, ner = _query_tools()
        out = answer_question(store, linker, ner, q.question, hops=q.hops, lang=lang)
    except Exception as e:
        if _is_unavailable(e):
            app.state.__dict__.pop("query_tools", None)  # reconnect on the next call
            raise HTTPException(503, "graph database unavailable, retry later") from e
        raise
    return {"question": q.question, "lang": lang, **out}


def _query_on_worker(question: str, hops: int, lang: str) -> dict[str, Any]:
    from celery.exceptions import TimeoutError as CeleryTimeout

    from entitygraph.worker import answer_query

    try:  # a question nobody picked up within the timeout is dropped, not answered to nobody later
        res = answer_query.apply_async(args=[question, hops, lang], expires=QUERY_TIMEOUT_S)
    except Exception as e:
        raise HTTPException(503, "queue unavailable, retry later") from e
    try:
        return res.get(timeout=QUERY_TIMEOUT_S, propagate=True)
    except CeleryTimeout as e:
        M.DEPENDENCY_DOWN.labels("query_timeout").inc()
        raise HTTPException(503, "the workers are busy, retry later", headers={"Retry-After": "10"}) from e
    except Exception as e:  # the graph or a backing service failed on the worker: the client may retry
        M.DEPENDENCY_DOWN.labels(type(e).__name__).inc()
        raise HTTPException(503, "a backing service is unavailable, retry later", headers={"Retry-After": "5"}) from e
    finally:
        res.forget()


def _is_unavailable(e: Exception) -> bool:
    from neo4j.exceptions import ServiceUnavailable, SessionExpired

    return isinstance(e, ServiceUnavailable | SessionExpired | ConnectionError | OSError)


def _warm_up() -> None:
    for attempt in range(60):  # Neo4j may come up after the API
        try:
            _store, _linker, ner = _query_tools()
            ner.predict(["warm up"])
            app.state.warm = True
            return
        except Exception:
            app.state.__dict__.pop("query_tools", None)
            time.sleep(min(2 ** attempt, 10))


def _store() -> Any:
    """A graph connection alone, for /readyz when the models live on the workers."""
    if not hasattr(app.state, "store"):
        from entitygraph.graph import Neo4jStore

        app.state.store = Neo4jStore()
    return app.state.store


def _query_tools() -> tuple[Any, Any, Any]:
    if not hasattr(app.state, "query_tools"):
        from entitygraph.cheap import get_ner
        from entitygraph.embed import get_embedder
        from entitygraph.graph import Neo4jStore
        from entitygraph.link import Linker, load_kb
        from entitygraph.pipeline import load_config

        emb = get_embedder()
        cfg = load_config(emb.name)
        app.state.query_tools = (Neo4jStore(), Linker(load_kb(), emb, cfg["link_threshold"], cfg.get("aliases")), get_ner())
    return app.state.query_tools


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    try:
        checks["redis"] = bool(_redis().ping())
    except Exception as e:
        checks["redis"] = f"down: {type(e).__name__}"
    return {"ok": checks.get("redis") is True, **checks}


@app.get("/readyz")
def readyz(response: Response) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    try:
        checks["redis"] = bool(_redis().ping())
    except Exception as e:
        checks["redis"] = f"down: {type(e).__name__}"
    tools = getattr(app.state, "query_tools", None)
    if tools is None and QUERY_ON == "worker":
        tools = (_store(),)
    if tools is None:
        checks["neo4j"] = "not connected yet"
    else:
        try:
            tools[0].ping()
            checks["neo4j"] = True
        except Exception as e:
            checks["neo4j"] = f"down: {type(e).__name__}"
    checks["models"] = bool(getattr(app.state, "warm", False)) or "loading"
    ok = all(v is True for v in checks.values())
    if not ok:
        response.status_code = 503
    return {"ok": ok, **checks}


@app.get("/metrics")
def metrics() -> Response:
    try:
        from entitygraph.worker import app as celery_app

        with celery_app.connection_or_acquire() as conn:
            M.QUEUE_DEPTH.set(conn.default_channel.client.llen("celery"))
    except Exception:
        pass
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
