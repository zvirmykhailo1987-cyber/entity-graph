# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The ontology: five node types, four relation types, and provenance on everything.

Every mention points at a character span of a stored document; every relation carries the sentence it was
read from. Nothing enters the graph without a way back to its source.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal["Person", "Org", "Location", "Event"]
ENTITY_TYPES: tuple[str, ...] = ("Person", "Org", "Location", "Event")
LANGS: tuple[str, ...] = ("uk", "ru", "en", "it", "pl")

# relation -> allowed (head types, tail types)
RELATIONS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "LOCATED_IN": (frozenset({"Org", "Event"}), frozenset({"Location"})),
    "AFFILIATED_WITH": (frozenset({"Person"}), frozenset({"Org"})),
    "INVOLVED_IN": (frozenset({"Person", "Org"}), frozenset({"Event"})),
    "FUNDS": (frozenset({"Org"}), frozenset({"Org", "Location"})),
}
RelationType = Literal["LOCATED_IN", "AFFILIATED_WITH", "INVOLVED_IN", "FUNDS"]

# Narratives are a closed, synthetic catalogue: a document pushes at most one.
NARRATIVES: dict[str, str] = {
    "grain_blocked": "claims that grain exports through the Black Sea or the Danube have stopped",
    "aid_stolen": "claims that humanitarian aid is being stolen or resold",
    "grid_collapse": "claims that the power grid will collapse this winter",
    "nuclear_risk": "claims that a radiation leak at a nuclear plant is imminent",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Document(BaseModel):
    id: str
    lang: str
    text: str
    source: str = "synthetic"

    @property
    def sha256(self) -> str:
        return sha256_text(self.text)


class Mention(BaseModel):
    start: int
    end: int
    text: str
    type: EntityType
    confidence: float = 1.0
    qid: str | None = None  # Wikidata id after linking, None = NIL
    entity_id: str | None = None  # graph node id after resolution


class Relation(BaseModel):
    head: int  # index into mentions
    tail: int
    type: RelationType
    sentence: str = ""  # provenance: the sentence the relation was read from


class Extraction(BaseModel):
    doc_id: str
    mentions: list[Mention] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    narrative: str | None = None
    path: Literal["cheap", "heavy", "heavy_failed", "cheap_model_off"] = "cheap"
    tokens_in: int = 0
    tokens_out: int = 0
    llm_attempts: int = 0
    ms: dict[str, float] = Field(default_factory=dict)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split on . ! ? and newlines; good enough for short posts (and documented as such)."""
    spans, start = [], 0
    for i, ch in enumerate(text):
        if ch in ".!?\n" and (i + 1 == len(text) or text[i + 1] in " \n"):
            if text[start : i + 1].strip():
                lead = len(text[start : i + 1]) - len(text[start : i + 1].lstrip())
                spans.append((start + lead, i + 1))
            start = i + 1
    if text[start:].strip():
        spans.append((start + len(text[start:]) - len(text[start:].lstrip()), len(text)))
    return spans


def sentence_of(text: str, pos: int) -> tuple[int, int]:
    prev_end = 0
    for s, e in sentence_spans(text):
        if prev_end <= pos < e:
            return s, e
        prev_end = e
    return 0, len(text)
