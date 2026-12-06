# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
import numpy as np
import pytest

from entitygraph.cheap import rule_relations
from entitygraph.link import Linker, load_kb
from entitygraph.ontology import Mention
from entitygraph.resolve import MentionRef, cluster_metrics, pair_score, resolve
from entitygraph.router import Router, train
from entitygraph.strsim import jaro_winkler


def test_jaro_winkler_reference_values():
    assert jaro_winkler("martha", "marhta") == pytest.approx(0.9611, abs=1e-4)
    assert jaro_winkler("dixon", "dicksonx") == pytest.approx(0.8133, abs=1e-4)
    assert jaro_winkler("abc", "abc") == 1.0 and jaro_winkler("abc", "") == 0.0


def test_cluster_metrics_on_a_known_case():
    gold = {"a": "1", "b": "1", "c": "2", "d": "2"}
    pred = {"a": "x", "b": "x", "c": "x", "d": "y"}
    m = cluster_metrics(gold, pred)
    assert m["pairwise_precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["pairwise_recall"] == pytest.approx(0.5)
    # B3 precision: a,b,c each 2/3 (their cluster has 3, 2 correct for a,b; 1 for c) -> (2/3+2/3+1/3+1)/4
    assert m["b3_precision"] == pytest.approx((2 / 3 + 2 / 3 + 1 / 3 + 1) / 4, abs=1e-4)
    assert m["b3_recall"] == pytest.approx((1 + 1 + 0.5 + 0.5) / 4, abs=1e-4)
    perfect = cluster_metrics(gold, gold)
    assert perfect["b3_f1"] == 1.0 and perfect["pairwise_f1"] == 1.0


def test_resolution_joins_spellings_and_surnames_but_not_strangers(hash_emb):
    refs = [MentionRef("1:0", "Олена Ткачук", "Person", None), MentionRef("2:0", "Ołena Tkaczuk", "Person", None),
            MentionRef("3:0", "Ткачук", "Person", None), MentionRef("4:0", "Ігор Гнатюк", "Person", None),
            MentionRef("5:0", "Київ", "Location", "Q1899"), MentionRef("6:0", "Kijowie", "Location", "Q1899")]
    out = resolve(refs, hash_emb, threshold=0.8)
    assert out["1:0"] == out["2:0"] == out["3:0"] != out["4:0"]
    assert out["5:0"] == out["6:0"] == "wd:Q1899"


def test_surname_rule_scores_high(hash_emb):
    e = hash_emb.encode(["Ткачук", "Олена Ткачук"])
    assert pair_score("Ткачук", "Олена Ткачук", e[0], e[1]) >= 0.95


@pytest.fixture(scope="module")
def linker():
    from entitygraph.embed import HashEmbedder

    return Linker(load_kb(), HashEmbedder(), threshold=0.5)


@pytest.mark.parametrize("text,etype,qid", [("Києві", "Location", "Q1899"), ("Kijowie", "Location", "Q1899"),
                                            ("Charków", "Location", "Q42308"), ("МВФ", "Org", "Q7804"),
                                            ("ООН", "Org", "Q1065")])
def test_linking_inflected_and_foreign_forms(linker, text, etype, qid):
    assert linker.link(text, etype, f"... {text} ...")[0] == qid


def test_unknown_names_are_nil(linker):
    assert linker.link("Vartova Data Lab", "Org", "Vartova Data Lab opens an office.")[0] is None


def test_mined_aliases_are_added_to_the_index():
    from entitygraph.embed import HashEmbedder

    lk = Linker(load_kb(), HashEmbedder(), threshold=0.5, extra_aliases={"Bank Odbudowy": "Q488981"})
    assert lk.alias_count == 1 and lk.link("Bank Odbudowy", "Org", "Bank Odbudowy otwiera biuro.")[0] == "Q488981"


def test_rule_relations_pick_the_nearest_head_and_the_lender():
    text = "За даними ОБСЄ, ЮНЕСКО розширює роботу у Львові. Укрзалізниця отримує кредит від ЄБРР."
    def m(s, t):
        i = text.index(s)
        return Mention(start=i, end=i + len(s), text=s, type=t)
    ms = [m("ОБСЄ", "Org"), m("ЮНЕСКО", "Org"), m("Львові", "Location"), m("Укрзалізниця", "Org"), m("ЄБРР", "Org")]
    rels = {(ms[r.head].text, r.type, ms[r.tail].text) for r in rule_relations(text, ms)}
    assert rels == {("ЮНЕСКО", "LOCATED_IN", "Львові"), ("ЄБРР", "FUNDS", "Укрзалізниця")}


def test_router_trains_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 20)).astype(np.float32)
    y = (x[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(int)
    r = train(x, y, emb_dim=20 - 14, epochs=150)
    assert r.meta["validation"]["recall"] >= 0.85
    path = tmp_path / "router.json"
    r.save(path)
    r2 = Router.load(path)
    assert np.allclose(r.scores(x), r2.scores(x), atol=1e-4)
    assert (r2.scores(x)[y == 1].mean()) > (r2.scores(x)[y == 0].mean())
