# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The graph: Neo4j Community in production, an in-memory twin for tests. Same interface, same semantics.

Every write is a MERGE on a natural key (document id; entity id; mention = document + entity + offset;
relation = head + type + tail + document), so processing a document twice changes nothing: the worker can
retry freely.

    (:Document {id, lang, sha256, text})-[:MENTIONS {start, end, text}]->(:Entity:Org {id, name, qid})
    (:Entity)-[:FUNDS {doc_id, sentence}]->(:Entity)            one edge per document that states it
    (:Document)-[:PUSHES]->(:Narrative {id})                    (:Document)-[:DUPLICATE_OF]->(:Document)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from entitygraph.ontology import NARRATIVES, RELATIONS


@dataclass
class DocWrite:
    doc_id: str
    lang: str
    sha256: str
    text: str
    source: str
    path: str
    narrative: str | None
    duplicate_of: str | None
    entities: list[dict[str, Any]] = field(default_factory=list)  # id, type, name, qid, keys
    mentions: list[dict[str, Any]] = field(default_factory=list)  # entity_id, start, end, text, confidence
    relations: list[dict[str, Any]] = field(default_factory=list)  # head_id, type, tail_id, sentence


class GraphStore(Protocol):
    def write(self, w: DocWrite) -> None: ...
    def has_document(self, doc_id: str) -> bool: ...
    def entities_by_keys(self, etype: str, keys: list[str]) -> list[dict[str, Any]]: ...
    def find_entities(self, name_keys: list[str]) -> list[dict[str, Any]]: ...
    def edges(self, entity_id: str) -> list[dict[str, Any]]: ...
    def stats(self) -> dict[str, int]: ...


class MemoryStore:
    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self.entities: dict[str, dict[str, Any]] = {}
        self.mentions: dict[tuple[str, str, int], dict[str, Any]] = {}
        self.rels: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    def write(self, w: DocWrite) -> None:
        self.docs[w.doc_id] = {"id": w.doc_id, "lang": w.lang, "sha256": w.sha256, "text": w.text, "source": w.source,
                               "path": w.path, "narrative": w.narrative, "duplicate_of": w.duplicate_of}
        for e in w.entities:
            cur = self.entities.setdefault(e["id"], {**e, "names": []})
            cur["keys"] = sorted(set(cur.get("keys", [])) | set(e.get("keys", [])))
            if e["name"] not in cur["names"]:
                cur["names"].append(e["name"])
        for m in w.mentions:
            self.mentions[(w.doc_id, m["entity_id"], m["start"])] = {**m, "doc_id": w.doc_id}
        for r in w.relations:
            self.rels[(r["head_id"], r["type"], r["tail_id"], w.doc_id)] = {**r, "doc_id": w.doc_id}

    def has_document(self, doc_id: str) -> bool:
        return doc_id in self.docs

    def entities_by_keys(self, etype: str, keys: list[str]) -> list[dict[str, Any]]:
        ks = set(keys)
        return [e for e in self.entities.values() if e["type"] == etype and ks & set(e.get("keys", []))]

    def find_entities(self, name_keys: list[str]) -> list[dict[str, Any]]:
        from entitygraph.translit import name_key

        wanted = set(name_keys)
        return [e for e in self.entities.values() if wanted & {name_key(n) for n in e["names"]}]

    def edges(self, entity_id: str) -> list[dict[str, Any]]:
        out = []
        for (h, t, tl, d), r in self.rels.items():
            if entity_id in (h, tl):
                other = tl if h == entity_id else h
                out.append({"type": t, "direction": "out" if h == entity_id else "in", "other": self.entities[other],
                            "doc_id": d, "sentence": r["sentence"], "doc_source": self.docs[d]["source"]})
        return out

    def stats(self) -> dict[str, int]:
        return {"documents": len(self.docs), "entities": len(self.entities), "mentions": len(self.mentions),
                "relations": len(self.rels)}


class Neo4jStore:
    def __init__(self, uri: str | None = None, user: str | None = None, password: str | None = None) -> None:
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(
            uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            auth=(user or os.environ.get("NEO4J_USER", "neo4j"), password or os.environ.get("NEO4J_PASSWORD", "entitygraph-local")),
            notifications_min_severity="WARNING",  # MATCH (a), (b) MERGE (a)-[..]->(b) is meant; no INFORMATION notes
            connection_timeout=10, max_transaction_retry_time=15)
        self.ensure_schema()

    def ping(self) -> None:
        self.driver.verify_connectivity()

    def close(self) -> None:
        self.driver.close()

    def ensure_schema(self) -> None:
        with self.driver.session() as s:
            s.run("CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE")
            s.run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE")
            s.run("CREATE CONSTRAINT narrative_id IF NOT EXISTS FOR (n:Narrative) REQUIRE n.id IS UNIQUE")
            s.run("CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)")
            for k, v in NARRATIVES.items():
                s.run("MERGE (n:Narrative {id: $id}) SET n.description = $d", id=k, d=v)

    def write(self, w: DocWrite) -> None:
        def tx(t: Any) -> None:
            t.run("MERGE (d:Document {id: $id}) SET d.lang = $lang, d.sha256 = $sha, d.text = $text, d.source = $source, "
                  "d.path = $path", id=w.doc_id, lang=w.lang, sha=w.sha256, text=w.text, source=w.source, path=w.path)
            for e in w.entities:
                label = e["type"]  # from the closed ontology, never from input
                assert label in ("Person", "Org", "Location", "Event")
                t.run(f"MERGE (e:Entity {{id: $id}}) ON CREATE SET e:{label}, e.type = $type, e.name = $name, e.qid = $qid, "
                      "e.names = [], e.keys = [] "
                      "SET e.names = CASE WHEN $name IN e.names THEN e.names ELSE e.names + $name END, "
                      "e.keys = e.keys + [k IN $keys WHERE NOT k IN e.keys]",
                      id=e["id"], type=e["type"], name=e["name"], qid=e.get("qid"), keys=e.get("keys", []))
            for m in w.mentions:
                t.run("MATCH (d:Document {id: $doc}), (e:Entity {id: $eid}) "
                      "MERGE (d)-[r:MENTIONS {start: $start}]->(e) SET r.end = $end, r.text = $text, r.confidence = $conf",
                      doc=w.doc_id, eid=m["entity_id"], start=m["start"], end=m["end"], text=m["text"], conf=m["confidence"])
            for r in w.relations:
                assert r["type"] in RELATIONS
                t.run(f"MATCH (h:Entity {{id: $h}}), (t:Entity {{id: $t}}) MERGE (h)-[r:{r['type']} {{doc_id: $doc}}]->(t) "
                      "SET r.sentence = $sentence", h=r["head_id"], t=r["tail_id"], doc=w.doc_id, sentence=r["sentence"])
            if w.narrative:
                t.run("MATCH (d:Document {id: $doc}), (n:Narrative {id: $n}) MERGE (d)-[:PUSHES]->(n)", doc=w.doc_id, n=w.narrative)
            if w.duplicate_of:
                t.run("MATCH (d:Document {id: $doc}), (o:Document {id: $o}) MERGE (d)-[:DUPLICATE_OF]->(o)",
                      doc=w.doc_id, o=w.duplicate_of)

        with self.driver.session() as s:
            s.execute_write(tx)

    def has_document(self, doc_id: str) -> bool:
        with self.driver.session() as s:
            return s.run("MATCH (d:Document {id: $id}) RETURN count(d) AS n", id=doc_id).single()["n"] > 0

    def entities_by_keys(self, etype: str, keys: list[str]) -> list[dict[str, Any]]:
        with self.driver.session() as s:
            res = s.run("MATCH (e:Entity {type: $t}) WHERE any(k IN e.keys WHERE k IN $keys) "
                        "RETURN e.id AS id, e.type AS type, e.name AS name, e.qid AS qid, e.names AS names, e.keys AS keys",
                        t=etype, keys=keys)
            return [dict(r) for r in res]

    def find_entities(self, name_keys: list[str]) -> list[dict[str, Any]]:
        from entitygraph.translit import name_key

        with self.driver.session() as s:
            rows = [dict(r) for r in s.run("MATCH (e:Entity) RETURN e.id AS id, e.type AS type, e.name AS name, "
                                           "e.qid AS qid, e.names AS names")]
        wanted = set(name_keys)
        return [e for e in rows if wanted & {name_key(n) for n in e["names"] or []}]

    def edges(self, entity_id: str) -> list[dict[str, Any]]:
        with self.driver.session() as s:
            res = s.run("MATCH (a:Entity {id: $id})-[r]-(b:Entity) MATCH (d:Document {id: r.doc_id}) "
                        "RETURN type(r) AS type, startNode(r) = a AS out, b {.id, .type, .name, .qid} AS other, "
                        "r.doc_id AS doc_id, r.sentence AS sentence, d.source AS doc_source", id=entity_id)
            return [{"type": r["type"], "direction": "out" if r["out"] else "in", "other": r["other"],
                     "doc_id": r["doc_id"], "sentence": r["sentence"], "doc_source": r["doc_source"]} for r in res]

    def stats(self) -> dict[str, int]:
        with self.driver.session() as s:
            r = s.run("CALL { MATCH (d:Document) RETURN count(d) AS documents } "
                      "CALL { MATCH (e:Entity) RETURN count(e) AS entities } "
                      "CALL { MATCH ()-[m:MENTIONS]->() RETURN count(m) AS mentions } "
                      "CALL { MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS relations } "
                      "RETURN documents, entities, mentions, relations").single()
            return dict(r)
