# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
import pytest
from fastapi.testclient import TestClient

import entitygraph.api as api


class FakeRedis:
    def __init__(self, allow=True):
        self.kv = {}
        self.allow = allow

    def set(self, k, v, nx=False, ex=None):
        if nx and k in self.kv:
            return None
        self.kv[k] = v
        return True

    def delete(self, k):
        self.kv.pop(k, None)

    def exists(self, k):
        return int(k in self.kv)

    def ping(self):
        return True

    def register_script(self, _):
        return lambda keys, args: 1 if self.allow else 0


@pytest.fixture
def client(monkeypatch):
    import entitygraph.worker as worker

    sent = []

    class Task:
        def __init__(self, i):
            self.id = i

    monkeypatch.setattr(worker.process_document, "apply_async", lambda args, task_id: sent.append(args[0]) or Task(task_id))
    fake = FakeRedis()
    api.app.state.redis = fake
    api.app.state.bucket = fake.register_script("")
    yield TestClient(api.app), sent, fake
    for k in ("redis", "bucket"):
        if hasattr(api.app.state, k):
            delattr(api.app.state, k)


def test_ingest_is_idempotent(client):
    c, sent, _ = client
    body = {"text": "ЄБРР фінансує ремонт мереж у Львові.", "lang": "uk"}
    r1 = c.post("/documents", json=body)
    r2 = c.post("/documents", json=body)
    assert r1.status_code == r2.status_code == 202
    assert r1.json()["id"] == r2.json()["id"]
    assert r1.json()["status"] == "queued" and r2.json()["status"] == "already_received"
    assert len(sent) == 1


def test_input_is_validated(client):
    c, _, _ = client
    assert c.post("/documents", json={"text": "x", "lang": "de"}).status_code == 422
    assert c.post("/documents", json={"text": "", "lang": "uk"}).status_code == 422
    assert c.post("/documents", json={"text": "x" * 6000, "lang": "uk"}).status_code == 422


def test_rate_limit_answers_429(client):
    c, _, fake = client
    fake.allow = False
    api.app.state.bucket = fake.register_script("")
    r = c.post("/documents", json={"text": "abc", "lang": "en"})
    assert r.status_code == 429 and r.headers["Retry-After"] == "1"
    assert c.get("/healthz").status_code == 200  # health is never limited


def test_broker_down_releases_the_claim(client, monkeypatch):
    import entitygraph.worker as worker

    c, _, fake = client

    def down(**_):
        raise ConnectionError("broker down")

    monkeypatch.setattr(worker.process_document, "apply_async", lambda args, task_id: down())
    r = c.post("/documents", json={"text": "abc def", "lang": "en"})
    assert r.status_code == 503 and not any(k.startswith("entitygraph:task:") for k in fake.kv)


def test_metrics_exposed(client):
    c, _, _ = client
    c.post("/documents", json={"text": "metrics please", "lang": "en"})
    body = c.get("/metrics").text
    assert "entitygraph_documents_ingested_total" in body


def test_unknown_document_is_404(client):
    c, _, _ = client
    assert c.get("/documents/api-nope").status_code == 404
