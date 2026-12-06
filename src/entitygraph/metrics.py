# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Prometheus metrics. The worker runs its own HTTP exporter; the API serves /metrics."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

DOCS_INGESTED = Counter("entitygraph_documents_ingested_total", "Documents accepted by the API", ["status"])
DOCS_PROCESSED = Counter("entitygraph_documents_processed_total", "Documents through the pipeline", ["path"])
DUPLICATES = Counter("entitygraph_duplicates_total", "Documents recognised as near-duplicates")
STEP_SECONDS = Histogram("entitygraph_step_seconds", "Time per pipeline step", ["step"],
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120))
LLM_TOKENS = Counter("entitygraph_llm_tokens_total", "Model tokens", ["direction"])
LLM_COST = Counter("entitygraph_llm_reference_cost_usd_total", "What the tokens would cost at the reference price")
TASK_RETRIES = Counter("entitygraph_task_retries_total", "Celery task retries")
TASK_FAILURES = Counter("entitygraph_task_failures_total", "Documents that failed for good, by error", ["error"])
DEPENDENCY_DOWN = Counter("entitygraph_dependency_down_total", "Requests answered 503 because Redis or Neo4j was down",
                          ["error"])
RATE_LIMITED = Counter("entitygraph_rate_limited_total", "Requests refused by the rate limiter")
ROUTER_SCORE = Histogram("entitygraph_router_score", "Router probability that a document needs the heavy model",
                         buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
QUEUE_DEPTH = Gauge("entitygraph_queue_depth", "Documents waiting in the broker")
