#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
# The one look at the held-out split, then the proof that it replays, then the stack end to end.
# Needs: the venv, the models (scripts/fetch_models.py), an Ollama at ENTITYGRAPH_OLLAMA_URL with the model pulled.
#
#   ENTITYGRAPH_LLM_MODEL=qwen2.5:1.5b LLM_SAMPLE=10 bash scripts/first_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
[ -x "$PY" ] || PY=.venv/bin/python
export PYTHONUTF8=1 PYTHONPATH=src HF_HUB_OFFLINE=1
MODEL=${ENTITYGRAPH_LLM_MODEL:-qwen2.5:1.5b}
SAMPLE=${LLM_SAMPLE:-10}

if [ -e evals/holdout_first_run/FIRST_RUN.sha256 ]; then
  echo "the first run is already frozen; nothing to do" >&2
  exit 1
fi

echo "== 1. holdout, e5 + GLiNER + $MODEL on $SAMPLE docs per language (records cassettes)"
ENTITYGRAPH_LLM_ENABLED=1 ENTITYGRAPH_LLM_MODEL="$MODEL" "$PY" -W ignore -m entitygraph.evals --llm-sample "$SAMPLE"

failed=$("$PY" -c "import json; print(json.load(open('evals/results/holdout.json', encoding='utf-8'))['components']['llm']['failed_no_answer'])")
if [ "$failed" != "0" ]; then
  echo "the model server failed on $failed documents: an outage, not a result; not freezing (fix it and run again)" >&2
  exit 2
fi

echo "== 2. freeze it"
"$PY" scripts/freeze_first_run.py

echo "== 3. replay only: the same numbers with no model call"
ENTITYGRAPH_REPLAY_ONLY=1 "$PY" -W ignore -m entitygraph.evals --verify

echo "== 4. the stack: docker compose up, one document end to end"
docker compose up -d --build --wait
"$PY" scripts/e2e_check.py
echo "done; stop it with: docker compose down"
