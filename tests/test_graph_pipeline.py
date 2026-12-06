# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
import pytest

from entitygraph.graph import MemoryStore
from entitygraph.graphrag import ask
from entitygraph.ontology import Document
from entitygraph.pipeline import Pipeline, doc_id_for

CFG = {"narrative_threshold": 0.99, "dedup_threshold": 0.95, "link_threshold": 0.5, "resolve_threshold": 0.8, "aliases": {}}
POST = "ЄБРР фінансує ремонт мереж у Львові. Олена Ткачук (НАТО) коментує ситуацію."


@pytest.fixture
def pipe(hash_emb):
    return Pipeline(MemoryStore(), embedder=hash_emb, ner_name="gazetteer", config=CFG, mode="cheap")


def test_one_document_end_to_end_in_memory(pipe):
    res = pipe.process(Document(id="d1", lang="uk", text=POST))
    ids = {e["id"] for e in res.entities}
    assert {"wd:Q488981", "wd:Q36036", "wd:Q7184"} <= ids
    assert any(e["type"] == "Person" and e["id"].startswith("nil:person:") for e in res.entities)
    rels = {(r["head_id"], r["type"], r["tail_id"]) for r in res.relations}
    assert ("wd:Q488981", "FUNDS", "wd:Q36036") in rels
    assert res.path == "cheap" and res.cost_usd == 0.0


def test_processing_twice_changes_nothing(pipe):
    doc = Document(id="d1", lang="uk", text=POST)
    pipe.process(doc)
    before = pipe.store.stats()
    pipe.process(doc)
    assert pipe.store.stats() == before


def test_a_repost_is_marked_as_duplicate(pipe):
    pipe.process(Document(id="d1", lang="uk", text=POST))
    res = pipe.process(Document(id="d2", lang="uk", text="RT: " + POST))
    assert res.duplicate_of == "d1"


def test_the_same_person_in_another_script_is_one_node(pipe):
    a = pipe.process(Document(id="d1", lang="uk", text=POST))
    b = pipe.process(Document(id="d2", lang="pl", text="Ołena Tkaczuk (NATO) komentuje sytuację w Kijowie."))
    pa = next(e["id"] for e in a.entities if e["type"] == "Person")
    pb = next(e["id"] for e in b.entities if e["type"] == "Person")
    assert pa == pb


def test_graphrag_cites_the_source_sentence(pipe):
    pipe.process(Document(id="d1", lang="uk", text=POST))
    ans = ask(pipe.store, "Who is connected to EBRD?", ["ЄБРР"], linker=pipe.linker)
    assert ans.lines and all(ln["doc_id"] == "d1" for ln in ans.lines)
    assert "ЄБРР фінансує ремонт мереж у Львові." in ans.text()
    assert ask(pipe.store, "Who is connected to Atlantis?", ["Atlantis"]).text().startswith("No entity")


def test_document_ids_are_stable_and_whitespace_blind():
    assert doc_id_for("a  b\nc") == doc_id_for("a b c") != doc_id_for("a b d")
