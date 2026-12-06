# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
import json

import httpx
import pytest

import entitygraph.llm as llm
from entitygraph.extract import heavy_extract, heavy_or_fallback
from entitygraph.ontology import Extraction

TEXT = "ЄБРР фінансує ремонт мереж у Львові. Олена Ткачук (НАТО) коментує ситуацію."
GOOD = {"entities": [{"text": "ЄБРР", "type": "Org"}, {"text": "Львові", "type": "Location"},
                     {"text": "Олена Ткачук", "type": "Person"}, {"text": "НАТО", "type": "Org"}],
        "relations": [{"head": 0, "type": "FUNDS", "tail": 1}, {"head": 2, "type": "AFFILIATED_WITH", "tail": 3}],
        "narrative": "none"}
BAD = {**GOOD, "entities": [{"text": "Львів", "type": "Location"}, *GOOD["entities"][1:]]}


class FakeOllama:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, url, json=None, timeout=None):  # noqa: A002
        self.calls.append(json)
        a = self.answers.pop(0)
        req = httpx.Request("POST", url)
        if isinstance(a, int):
            return httpx.Response(a, request=req)
        return httpx.Response(200, request=req, json={"message": {"content": __import__("json").dumps(a)},
                                                      "prompt_eval_count": 300, "eval_count": 80})


def test_validate_names_each_problem():
    assert llm.validate(TEXT, GOOD) == []
    errs = llm.validate(TEXT, BAD)
    assert any("not written in the post" in e for e in errs)
    wrong_type = {**GOOD, "relations": [{"head": 1, "type": "FUNDS", "tail": 0}]}
    assert any("cannot go from Location" in e for e in llm.validate(TEXT, wrong_type))


def test_invalid_answer_is_sent_back_and_retried(cassettes, monkeypatch):
    fake = FakeOllama([BAD, GOOD])
    monkeypatch.setattr(llm.httpx, "post", fake)
    res = llm.LLMClient(rate_per_s=100).extract(TEXT)
    assert res.attempts == 2 and not res.salvaged and res.data == GOOD
    assert "not written in the post" in fake.calls[1]["messages"][-1]["content"]
    assert fake.calls[0]["format"]["properties"]["entities"]["items"]["properties"]["type"]["enum"]
    assert res.tokens_in == 600 and res.tokens_out == 160


def test_transport_errors_back_off_then_succeed(cassettes, monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    monkeypatch.setattr(llm.random, "random", lambda: 0.0)
    monkeypatch.setattr(llm.httpx, "post", FakeOllama([503, 429, GOOD]))
    assert llm.LLMClient(rate_per_s=100).extract(TEXT).attempts == 1
    assert [s for s in slept if s >= 0.5] == [1.0, 2.0]  # exponential backoff (token-bucket waits are tiny)


def test_never_valid_is_salvaged_not_trusted(cassettes, monkeypatch):
    bad2 = {**BAD, "narrative": "aid_stolen"}
    bad3 = {**BAD, "narrative": "grid_collapse"}
    fake = FakeOllama([BAD, bad2, bad3][: llm.MAX_ATTEMPTS])
    monkeypatch.setattr(llm.httpx, "post", fake)
    res = llm.LLMClient(rate_per_s=100).extract(TEXT)
    assert res.salvaged and res.attempts == llm.MAX_ATTEMPTS
    assert [c["options"]["temperature"] for c in fake.calls] == [0.0] + [llm.RETRY_TEMPERATURE] * (llm.MAX_ATTEMPTS - 1)
    assert all(e["text"] in TEXT for e in res.data["entities"])
    assert "Львів" not in [e["text"] for e in res.data["entities"]]


def test_cassette_replay_and_replay_only(cassettes, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", FakeOllama([GOOD]))
    first = llm.LLMClient(rate_per_s=100).extract(TEXT)
    assert not first.cached and list(cassettes.rglob("*.json"))

    def boom(*a, **k):
        raise AssertionError("a replayed answer must not call the server")

    monkeypatch.setattr(llm.httpx, "post", boom)
    monkeypatch.setenv("ENTITYGRAPH_REPLAY_ONLY", "1")
    again = llm.LLMClient(rate_per_s=100).extract(TEXT)
    assert again.cached and again.data == GOOD
    with pytest.raises(llm.LLMUnavailable):
        llm.LLMClient(rate_per_s=100).extract("a post nobody recorded")


def test_heavy_spans_point_into_the_text(cassettes, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", FakeOllama([GOOD]))
    ex = heavy_extract("d1", TEXT, llm.LLMClient(rate_per_s=100))
    assert [TEXT[m.start:m.end] for m in ex.mentions] == ["ЄБРР", "Львові", "Олена Ткачук", "НАТО"]
    assert {(ex.mentions[r.head].text, r.type, ex.mentions[r.tail].text) for r in ex.relations} == {
        ("ЄБРР", "FUNDS", "Львові"), ("Олена Ткачук", "AFFILIATED_WITH", "НАТО")}
    assert ex.relations[0].sentence.startswith("ЄБРР")


def test_no_model_falls_back_to_the_cheap_result(cassettes, monkeypatch):
    monkeypatch.setenv("ENTITYGRAPH_LLM_ENABLED", "0")
    cheap = Extraction(doc_id="d1", path="cheap")
    out = heavy_or_fallback("d1", TEXT, llm.LLMClient(rate_per_s=100), cheap)
    assert out.path == "heavy_failed"


def test_token_bucket_spaces_requests(monkeypatch):
    slept = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: slept.append(s))
    b = llm.TokenBucket(rate_per_s=2, burst=1)
    b.acquire()
    t = [0.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: t[0])
    b.updated, b.tokens = 0.0, 0.0

    def sleep(s):
        slept.append(s)
        t[0] += s

    monkeypatch.setattr(llm.time, "sleep", sleep)
    b.acquire()
    assert slept and abs(slept[-1] - 0.5) < 1e-6


def test_reference_cost():
    assert llm.reference_cost_usd(1_000_000, 1_000_000) == pytest.approx(sum(llm.REFERENCE_PRICE))


def test_schema_is_strict():
    s = json.dumps(llm.SCHEMA)
    assert s.count('"additionalProperties": false') == 3


def test_backwards_relation_is_flipped_not_retried(cassettes, monkeypatch):
    flipped = {**GOOD, "relations": [{"head": 1, "type": "FUNDS", "tail": 0}, {"head": 3, "type": "AFFILIATED_WITH", "tail": 2}]}
    fake = FakeOllama([flipped])
    monkeypatch.setattr(llm.httpx, "post", fake)
    res = llm.LLMClient(rate_per_s=100).extract(TEXT)
    assert res.attempts == 1 and len(fake.calls) == 1 and res.data["relations"] == GOOD["relations"]


def test_relations_by_entity_text_become_indexes(cassettes, monkeypatch):
    by_text = {**GOOD, "relations": [{"head": "ЄБРР", "type": "FUNDS", "tail": "Львові"},
                                     {"head": "Олена Ткачук", "type": "AFFILIATED_WITH", "tail": "нато"}]}
    unknown = {**GOOD, "relations": [{"head": "ЄБРР", "type": "FUNDS", "tail": "Львів"}]}
    fake = FakeOllama([unknown, by_text])
    monkeypatch.setattr(llm.httpx, "post", fake)
    res = llm.LLMClient(rate_per_s=100).extract(TEXT)
    assert res.attempts == 2 and res.data["relations"] == GOOD["relations"]
    feedback = fake.calls[1]["messages"][-1]["content"]
    assert "'Львів' is not the text of any entity" in feedback and "indexes that do not exist" not in feedback


def test_heavy_path_shows_the_model_the_cheap_candidates(cassettes, monkeypatch):
    from entitygraph.ontology import Mention

    fake = FakeOllama([GOOD])
    monkeypatch.setattr(llm.httpx, "post", fake)
    cheap = Extraction(doc_id="d1", path="cheap",
                       mentions=[Mention(start=0, end=4, text="ЄБРР", type="Org", confidence=0.9)])
    out = heavy_or_fallback("d1", TEXT, llm.LLMClient(rate_per_s=100), cheap)
    assert out.path == "heavy"
    user = fake.calls[0]["messages"][1]["content"]
    assert user.startswith(TEXT) and 'candidates (it can be wrong or miss some): "ЄБРР" Org' in user


def test_the_same_wrong_answer_twice_stops_the_retries(cassettes, monkeypatch):
    monkeypatch.setattr(llm, "MAX_ATTEMPTS", 3)
    fake = FakeOllama([BAD, BAD, GOOD])
    monkeypatch.setattr(llm.httpx, "post", fake)
    res = llm.LLMClient(rate_per_s=100).extract(TEXT)
    assert res.salvaged and res.attempts == 2 and len(fake.calls) == 2


def test_a_relation_with_only_one_possible_type_is_retyped():
    data = {"entities": GOOD["entities"], "relations": [{"head": 2, "type": "INVOLVED_IN", "tail": 3},
                                                        {"head": 0, "type": "AFFILIATED_WITH", "tail": 1}]}
    assert llm.repair(data) == 1
    assert data["relations"][0]["type"] == "AFFILIATED_WITH"  # Person -> Org has one possible type
    assert data["relations"][1]["type"] == "AFFILIATED_WITH"  # Org -> Location: LOCATED_IN or FUNDS, left to the model
