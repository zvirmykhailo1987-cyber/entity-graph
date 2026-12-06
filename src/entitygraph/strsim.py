# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Jaro-Winkler similarity in plain Python (names are short; no compiled dependency needed)."""

from __future__ import annotations


def jaro(a: str, b: str) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    window = max(la, lb) // 2 - 1
    ma, mb = [False] * la, [False] * lb
    matches = 0
    for i, ch in enumerate(a):
        for j in range(max(0, i - window), min(lb, i + window + 1)):
            if not mb[j] and b[j] == ch:
                ma[i] = mb[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    bs = [b[j] for j in range(lb) if mb[j]]
    transpositions = sum(1 for i, k in zip((i for i in range(la) if ma[i]), range(matches), strict=False) if a[i] != bs[k]) / 2
    return (matches / la + matches / lb + (matches - transpositions) / matches) / 3


def jaro_winkler(a: str, b: str, p: float = 0.1) -> float:
    j = jaro(a, b)
    prefix = 0
    for x, y in zip(a[:4], b[:4], strict=False):
        if x != y:
            break
        prefix += 1
    return j + prefix * p * (1 - j)
