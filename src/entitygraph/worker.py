# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Celery worker: ``process_document``, and ``answer_query`` when the API leaves the models to the workers;
Redis as broker and result backend.

Idempotent by construction (graph writes are MERGEs on natural keys, the document id is a hash of the text),
so ``acks_late`` plus retries with exponential backoff cannot duplicate anything. The pipeline is built once
per worker process; the worker exposes Prometheus metrics on its own port.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from typing import Any

from celery import Celery
from celery.signals import worker_process_init

from entitygraph import metrics as M
from entitygraph.ontology import Document

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
app = Celery("entitygraph", broker=REDIS_URL, backend=REDIS_URL)
app.conf.update(task_acks_late=True, task_reject_on_worker_lost=True, worker_prefetch_multiplier=1, task_track_started=True,
                task_serializer="json", result_serializer="json", accept_content=["json"], result_expires=86400,
                task_default_rate_limit=os.environ.get("ENTITYGRAPH_TASK_RATE", "20/s"),
                # with Redis as broker, a task whose worker died is handed out again only after this many seconds;
                # Celery's default is an hour. It must stay above the slowest task (a model call with retries).
                broker_transport_options={"visibility_timeout": int(os.environ.get("ENTITYGRAPH_VISIBILITY_TIMEOUT", "900"))},
                result_backend_transport_options={"visibility_timeout": int(os.environ.get("ENTITYGRAPH_VISIBILITY_TIMEOUT", "900"))})

_PIPELINE: Any = None
_BUILD = threading.Lock()  # the warm-up thread and the first task must not load the models twice (memory ceiling)


def pipeline() -> Any:
    global _PIPELINE
    with _BUILD:
        if _PIPELINE is None:
            from entitygraph.graph import Neo4jStore
            from entitygraph.pipeline import Pipeline, env_mode

            _PIPELINE = Pipeline(Neo4jStore(), redis_url=REDIS_URL, mode=env_mode())
        return _PIPELINE


def _warm_up() -> None:
    """Load the models when the worker process starts, not on the first post (about 25 s on a small server)."""
    # Neo4j or Redis not reachable yet: the first task builds the pipeline and retries as usual
    with contextlib.suppress(Exception):
        pipeline().ner.predict(["warm up"])


@worker_process_init.connect
def _start_exporter(**_: Any) -> None:
    port = int(os.environ.get("ENTITYGRAPH_WORKER_METRICS_PORT", "0"))
    if port:
        from prometheus_client import start_http_server

        start_http_server(port)
    if os.environ.get("ENTITYGRAPH_WORKER_WARM_UP", "1") == "1":
        threading.Thread(target=_warm_up, daemon=True).start()


class TransientError(RuntimeError):
    pass


def _transient(e: Exception) -> bool:
    """Errors worth a retry: a dependency that is down or busy, not a bad document."""
    from neo4j.exceptions import ServiceUnavailable, SessionExpired
    from neo4j.exceptions import TransientError as NeoTransient
    from redis.exceptions import ConnectionError as RedisConnection
    from redis.exceptions import TimeoutError as RedisTimeout

    return isinstance(e, ServiceUnavailable | SessionExpired | NeoTransient | RedisConnection | RedisTimeout
                      | ConnectionError | TimeoutError)


# Retries wait 2, 4, 8 ... 120 s, about 6 minutes in all: longer than a Neo4j or Redis restart. No jitter: Celery's
# jitter draws each wait from 0 up to the step, so six retries could all land within seconds and give up on a post
# while Neo4j was still starting (seen once in about seventy posts sent while Neo4j was stopped). One worker process
# by default, so there is no herd for jitter to spread.
RETRY_BACKOFF_S, RETRY_BACKOFF_MAX_S, MAX_RETRIES = 2, 120, 8


@app.task(bind=True, name="entitygraph.process_document", autoretry_for=(TransientError, ConnectionError, OSError),
          retry_backoff=RETRY_BACKOFF_S, retry_backoff_max=RETRY_BACKOFF_MAX_S, retry_jitter=False, max_retries=MAX_RETRIES)
def process_document(self: Any, doc: dict[str, Any]) -> dict[str, Any]:
    if self.request.retries:
        M.TASK_RETRIES.inc()
    try:
        p = pipeline()
    except Exception as e:  # Neo4j not up yet, Redis gone: retry later
        raise TransientError(str(e)) from e
    t0 = time.perf_counter()
    try:
        res = p.process(Document(**doc))
    except Exception as e:
        if _transient(e):
            global _PIPELINE
            _PIPELINE = None  # rebuild connections on the retry
            raise TransientError(f"{type(e).__name__}: {e}") from e
        M.TASK_FAILURES.labels(type(e).__name__).inc()
        raise
    M.DOCS_PROCESSED.labels(res.path).inc()
    if res.duplicate_of:
        M.DUPLICATES.inc()
    for step, ms in res.ms.items():
        M.STEP_SECONDS.labels(step).observe(ms / 1000)
    M.STEP_SECONDS.labels("total").observe(time.perf_counter() - t0)
    M.LLM_TOKENS.labels("in").inc(res.tokens_in)
    M.LLM_TOKENS.labels("out").inc(res.tokens_out)
    M.LLM_COST.inc(res.reference_cost_usd)
    if res.router_score is not None:
        M.ROUTER_SCORE.observe(res.router_score)
    return res.as_dict()


QUERY_QUEUE = "query"  # the worker listens to it first (-Q query,celery), so a question does not wait behind posts
app.conf.task_routes = {"entitygraph.answer_query": {"queue": QUERY_QUEUE}}


@app.task(name="entitygraph.answer_query")
def answer_query(question: str, hops: int, lang: str) -> dict[str, Any]:
    """/query run where the models already are (``ENTITYGRAPH_QUERY_ON=worker``): the API then loads no model at all,
    which halves the memory of a small deployment. No retries: a person is waiting, and the API answers 503 instead."""
    from entitygraph.graphrag import answer_question

    p = pipeline()
    try:
        return answer_question(p.store, p.linker, p.ner, question, hops=hops, lang=lang)
    except Exception as e:
        if _transient(e):
            global _PIPELINE
            _PIPELINE = None
        raise
