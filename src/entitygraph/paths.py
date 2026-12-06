# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("ENTITYGRAPH_HOME", Path(__file__).resolve().parents[2]))
DATA = HOME / "data"
KB_FILE = DATA / "kb" / "wikidata_kb.jsonl"
MODELS = HOME / "models"
EVALS = HOME / "evals"
