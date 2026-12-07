# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Inject one known bug at a time and check that the test that guards it fails. Restores every file.

    python scripts/mutation_check.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
SRC = HOME / "src" / "entitygraph"

MUTANTS = [
    ("llm.py", 'e["text"] not in text', 'e["text"] in "~"', "tests/test_llm.py::test_validate_names_each_problem",
     "the model may invent entity text that is not in the post"),
    ("llm.py", "if replay_only():\n            raise", "if False:\n            raise", "tests/test_llm.py::test_cassette_replay_and_replay_only",
     "replay-only mode would call the model server"),
    ("llm.py", "delay *= 2", "delay *= 0", "tests/test_llm.py::test_transport_errors_back_off_then_succeed",
     "retries would not back off"),
    ("llm.py", 'r["head"], r["tail"] = t, h', "pass", "tests/test_llm.py::test_backwards_relation_is_flipped_not_retried",
     "a relation written backwards would cost a second model call instead of a flip"),
    ("llm.py", "            if rec[\"content\"] in previous:", "            if False:",
     "tests/test_llm.py::test_the_same_wrong_answer_twice_stops_the_retries",
     "the same wrong answer would be asked for again"),
    ("llm.py", "        elif len(forward) == 1:", "        elif False:",
     "tests/test_llm.py::test_a_relation_with_only_one_possible_type_is_retyped",
     "a relation whose ends allow one type only would cost a second call"),
    ("translit.py", '("cz", "h")', '("cz", "c")', "tests/test_translit.py::test_spellings_across_schemes_share_a_block",
     "Polish cz would no longer block with Ukrainian ч"),
    ("resolve.py", "return 0.95", "return 0.5", "tests/test_components.py::test_resolution_joins_spellings_and_surnames_but_not_strangers",
     "a surname after a full name would not join"),
    ("resolve.py", "bp += inter / len(p)", "bp += inter / len(g)", "tests/test_components.py::test_cluster_metrics_on_a_known_case",
     "B-cubed precision computed against the wrong cluster"),
    ("graph.py", "self.rels[(r[\"head_id\"], r[\"type\"], r[\"tail_id\"], w.doc_id)]",
     "self.rels[(r[\"head_id\"], r[\"type\"], r[\"tail_id\"], w.doc_id, len(self.rels))]",
     "tests/test_graph_pipeline.py::test_processing_twice_changes_nothing", "writes would not be idempotent"),
    ("api.py", 'if r.set(task_key, "pending", nx=True, ex=86400):', "if True:",
     "tests/test_api.py::test_ingest_is_idempotent", "the same post would be queued twice"),
    ("api.py", "            r.delete(task_key)\n", "", "tests/test_api.py::test_broker_down_releases_the_claim",
     "a broker outage would leave the post claimed forever"),
    ("cheap.py", "rels.append(Relation(head=before[-1]", "rels.append(Relation(head=before[0]",
     "tests/test_components.py::test_rule_relations_pick_the_nearest_head_and_the_lender", "the farthest organisation would get the place"),
    ("extract.py", "        if how == \"fill\" and r.sentence in busy:", "        if False:",
     "tests/test_hardening.py::test_fill_adds_only_where_the_cheap_path_found_nothing",
     "fill would add model relations where the cheap path already found one"),
    ("pipeline.py", "if go_heavy and not llm_enabled():", "if False:",
     "tests/test_hardening.py::test_the_model_switched_off_is_said_not_hidden",
     "a switched-off model would show as a failed one"),
    ("worker.py", "| RedisConnection | RedisTimeout", "",
     "tests/test_hardening.py::test_a_redis_outage_inside_the_task_is_retried_not_failed",
     "a Redis outage inside a task would fail the post for good"),
    ("api.py", "if lang is None or conf < MIN_LANG_CONFIDENCE:", "if lang is None:",
     "tests/test_hardening.py::test_an_undetectable_language_asks_for_lang",
     "a language guessed from nothing would be accepted"),
    ("api.py", "for cls in (RedisError, ServiceUnavailable, SessionExpired, ConnectionError):", "for cls in ():",
     "tests/test_hardening.py::test_ingest_answers_503_when_redis_is_down",
     "a Redis outage would answer 500 instead of a retryable 503"),
    ("graphrag.py", "verb = PHRASES[lang][e[\"type\"]]", "verb = PHRASES[\"en\"][e[\"type\"]]",
     "tests/test_hardening.py::test_the_answer_speaks_the_language_of_the_question",
     "answers would be in English whatever the question"),
    ("llm.py", "    except FileExistsError:\n        return json.loads(path.read_text(encoding=\"utf-8\"))",
     "    except FileExistsError:\n        path.write_text(tmp.read_text(encoding=\"utf-8\"), encoding=\"utf-8\")",
     "tests/test_hardening.py::test_a_cassette_is_written_once_and_the_first_answer_wins",
     "two runs at once would overwrite each other's recorded answers and break the replay"),
    ("graphrag.py", "if not self.focus:", "if False:", "tests/test_graph_pipeline.py::test_graphrag_cites_the_source_sentence",
     "an unknown entity would get an empty answer instead of saying so"),
    ("api.py", 'last = fwd.rsplit(",", 1)[-1].strip()', 'last = fwd.split(",", 1)[0].strip()',
     "tests/test_hardening.py::test_behind_a_proxy_each_visitor_has_a_bucket_of_their_own",
     "a visitor could pick their own rate-limit bucket by forging X-Forwarded-For"),
    ("api.py", '    if QUERY_ON == "worker":\n        return {"question"', '    if False:\n        return {"question"',
     "tests/test_hardening.py::test_query_on_worker_sends_the_question_and_returns_the_answer",
     "a small deployment would load the models into the API as well"),
    ("api.py", "    except CeleryTimeout as e:", "    except ZeroDivisionError as e:",
     "tests/test_hardening.py::test_query_on_worker_answers_503_when_it_cannot",
     "a busy worker would be reported as a broken backing service"),
    ("worker.py", "    with _BUILD:\n", "    if True:\n", "tests/test_hardening.py::test_the_warm_up_and_the_first_task_build_one_pipeline",
     "the warm-up and the first post would each load the models, twice the memory"),
    ("worker.py", "retry_jitter=False", "retry_jitter=True", "tests/test_hardening.py::test_a_post_outlasts_a_neo4j_restart",
     "the retries of a post could all fall within seconds and give up while Neo4j restarts"),
]


def main() -> int:
    failed = 0
    for fname, old, new, test, why in MUTANTS:
        path = SRC / fname
        orig = path.read_text(encoding="utf-8")
        if orig.count(old) != 1:
            print(f"SETUP  {fname}: pattern found {orig.count(old)} times: {old!r}")
            failed += 1
            continue
        try:
            path.write_text(orig.replace(old, new), encoding="utf-8")
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", test], cwd=HOME, capture_output=True, text=True)
        finally:
            path.write_text(orig, encoding="utf-8")
        caught = r.returncode != 0
        failed += 0 if caught else 1
        print(f"{'caught' if caught else 'MISSED'}  {fname}: {why}  [{test.split('::')[1]}]")
    print(f"{len(MUTANTS) - failed} of {len(MUTANTS)} mutants caught")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
