# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""End to end against a running stack (``docker compose up``): one post through API -> Celery -> Neo4j,
then the same post again (idempotency), a GraphRAG question with its source, and the metrics.

    python scripts/e2e_check.py [--api http://localhost:8000]
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

POST = {"lang": "uk", "source": "e2e",
        "text": "ЄБРР фінансує ремонт мереж у Львові. Олена Ткачук (НАТО) коментує ситуацію у Києві."}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    c = httpx.Client(base_url=a.api, timeout=60)
    deadline = time.time() + a.timeout
    while True:
        try:
            if c.get("/healthz").json().get("ok"):
                break
        except httpx.HTTPError:
            pass
        if time.time() > deadline:
            print("FAIL api never became healthy")
            return 1
        time.sleep(2)
    r = c.post("/documents", json=POST)
    assert r.status_code == 202, r.text
    doc_id = r.json()["id"]
    first_status = r.json()["status"]
    print("queued", doc_id, first_status)
    while True:
        s = c.get(f"/documents/{doc_id}").json()
        if s["state"] in ("SUCCESS", "FAILURE"):
            break
        if time.time() > deadline:
            print("FAIL still", s["state"])
            return 1
        time.sleep(1)
    assert s["state"] == "SUCCESS", s
    res = s["result"]
    ents = {e["id"]: e for e in res["entities"]}
    print("path", res["path"], "entities", sorted(ents), "relations", [(x["head_id"], x["type"], x["tail_id"]) for x in res["relations"]])
    assert "wd:Q488981" in ents and "wd:Q36036" in ents, "EBRD and Lviv must be linked to Wikidata"
    assert any(x["type"] == "FUNDS" and x["head_id"] == "wd:Q488981" for x in res["relations"])

    again = c.post("/documents", json=POST).json()
    assert again["id"] == doc_id and again["status"] == "already_received", again

    # the first query after a start loads GLiNER and e5 into the API (about 80 s on a busy CPU)
    q = c.post("/query", json={"question": "Хто пов'язаний з ЄБРР?"}, timeout=a.timeout).json()
    print("answer:\n" + q["answer"])
    assert q["evidence"] and any(ev["doc_id"] == doc_id for ev in q["evidence"]), q
    assert "ЄБРР фінансує ремонт мереж у Львові." in q["answer"]

    import os

    from neo4j import GraphDatabase

    drv = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
                               auth=("neo4j", os.environ.get("NEO4J_PASSWORD", "entitygraph-local")))
    with drv.session() as s4:
        n_docs = s4.run("MATCH (d:Document {id: $id}) RETURN count(d) AS n", id=doc_id).single()["n"]
        n_mentions = s4.run("MATCH (:Document {id: $id})-[m:MENTIONS]->() RETURN count(m) AS n", id=doc_id).single()["n"]
        prov = s4.run("MATCH (h:Entity {id: 'wd:Q488981'})-[r:FUNDS {doc_id: $id}]->(t) RETURN r.sentence AS s", id=doc_id).single()
    drv.close()
    assert n_docs == 1 and n_mentions >= 4 and prov and "ЄБРР" in prov["s"], (n_docs, n_mentions, prov)
    print(f"neo4j: 1 document, {n_mentions} mentions, FUNDS edge with its sentence")

    m = c.get("/metrics").text
    assert "entitygraph_documents_ingested_total" in m
    w = httpx.get(a.api.replace(":8000", ":9100") + "/metrics", timeout=10).text
    # a stack that already holds this post (a restart with the volumes kept) does not process it again
    fresh = first_status != "already_received"
    assert ('entitygraph_documents_processed_total{path=' if fresh else "entitygraph_documents_processed_total") in w
    print("metrics: api and worker exporters answer")
    print("E2E OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
