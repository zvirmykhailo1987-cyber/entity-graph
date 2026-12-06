# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
import json

from entitygraph.ontology import RELATIONS
from entitygraph.paths import DATA, KB_FILE
from entitygraph.synth import SPLITS, generate


def test_splits_on_disk_come_out_of_their_seeds():
    for split, (n, seed) in SPLITS.items():
        body = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in generate(split, n, seed))
        assert (DATA / "synth" / f"{split}.jsonl").read_text(encoding="utf-8") == body


def test_gold_spans_relations_and_people():
    kb_qids = {json.loads(line)["qid"] for line in KB_FILE.read_text(encoding="utf-8").splitlines()}
    dev, hold = generate("dev", 120, 11), generate("holdout", 120, 29)
    for d in dev + hold:
        for m in d["mentions"]:
            assert d["text"][m["start"]:m["end"]] == m["text"]
            if m["type"] == "Person":
                assert m["qid"] is None and m["cluster"].startswith("person:")
            if m["qid"]:
                assert m["qid"] in kb_qids
        for r in d["relations"]:
            heads, tails = RELATIONS[r["type"]]
            assert d["mentions"][r["head"]]["type"] in heads and d["mentions"][r["tail"]]["type"] in tails
            assert r["sentence"] in d["text"]


def test_holdout_people_and_templates_are_new():
    dev, hold = generate("dev", 600, 11), generate("holdout", 300, 29)
    dev_people = {m["cluster"] for d in dev for m in d["mentions"] if m["type"] == "Person"}
    hold_people = {m["cluster"] for d in hold for m in d["mentions"] if m["type"] == "Person"}
    assert dev_people and hold_people and not dev_people & hold_people
    assert any("За даними" in d["text"] for d in hold) and not any("За даними" in d["text"] for d in dev)
