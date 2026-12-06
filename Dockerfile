# entity-graph: API and worker image (CPU only). The models are not baked in: the compose `models` service
# fills the HF_HOME volume once at pinned revisions (or reuses a host cache), and api/worker then run offline.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONUTF8=1 \
    HF_HOME=/hf ENTITYGRAPH_HOME=/app
WORKDIR /app
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.lock pyproject.toml ./
RUN pip install -r requirements.lock
COPY scripts/fetch_models.py scripts/e2e_check.py scripts/
COPY src ./src
COPY data ./data
COPY models ./models
COPY evals/cassettes ./evals/cassettes
RUN pip install --no-deps -e . && useradd -u 10001 -m app && mkdir -p /hf && chown -R app /app /hf
USER app
EXPOSE 8000 9100
CMD ["uvicorn", "entitygraph.api:app", "--host", "0.0.0.0", "--port", "8000"]
