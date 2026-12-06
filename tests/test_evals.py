# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from entitygraph.evals import compare, strip_timing
from entitygraph.scoring import micro, percentile, wilson


def test_compare_tolerates_noise_and_catches_changes():
    a = {"f1": 0.812, "n": 300, "_timing": {"ms": 5}, "name": "x"}
    assert compare(strip_timing(a), strip_timing({**a, "f1": 0.815, "_timing": {"ms": 9}})) == []
    assert compare(a, {**a, "f1": 0.85})
    assert compare(a, {**a, "n": 280})
    assert compare(a, {**a, "name": "y"})


def test_micro_and_helpers():
    m = micro([({1, 2, 3}, {2, 3, 4}), ({5}, set())])
    assert (m["tp"], m["predicted"], m["gold"]) == (2, 3, 4)
    assert wilson(0, 0) == [0.0, 1.0] and wilson(50, 100)[0] < 0.5 < wilson(50, 100)[1]
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
