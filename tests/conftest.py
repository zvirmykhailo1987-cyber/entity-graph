# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
import os

import pytest

os.environ.setdefault("ENTITYGRAPH_EMBEDDER", "hash")
os.environ.setdefault("ENTITYGRAPH_NER", "gazetteer")


@pytest.fixture
def hash_emb():
    from entitygraph.embed import HashEmbedder

    return HashEmbedder()


@pytest.fixture
def cassettes(tmp_path, monkeypatch):
    import entitygraph.llm as llm

    monkeypatch.setattr(llm, "CASSETTES", tmp_path / "cassettes")
    monkeypatch.setenv("ENTITYGRAPH_REPLAY_ONLY", "0")
    monkeypatch.setenv("ENTITYGRAPH_LLM_ENABLED", "1")
    return tmp_path / "cassettes"
