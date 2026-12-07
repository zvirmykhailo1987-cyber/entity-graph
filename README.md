# entity-graph

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

**Live demo:** https://entity-graph.159.195.219.73.sslip.io/docs — the API with its interactive docs, on a small shared server
(`/query` on the worker, the language model off, one worker process). Anything posted there is public, and the graph is emptied
every night at 04:05 CET. Up to 5 requests at once per visitor, then 1 a second.

**Short posts in Ukrainian, Russian, English, Italian and Polish go in. A knowledge graph comes out, and every edge in it says which
post and which sentence it was read from.** `entity-graph` finds people, organisations, places and events, and the relations
between them. It decides which spellings name the same thing (Київ, Киев, Kyiv, Kijów), links what it can to Wikidata and keeps the rest as
new entities. It notices reposts and the claims a post repeats. All of it is written to Neo4j, and the graph answers questions
with the source sentence attached.

Most posts are handled by a small model (GLiNER) and rules. A router trained with PyTorch picks the posts this cheap path is likely to
get wrong and sends only those to a local language model. That model answers in JSON constrained to a schema. Its answer is checked in
code, and when something is off it is sent back with the list of problems. The question this demo measures is what the router saves
against sending every post to the model, and what it costs in quality.

Everything runs on free software and free models, locally. The posts are synthetic. The organisations, places and events in them are
public and real, and the people are invented.

The code was written with AI agents, under the direction, tests and reviews of the author.

## Results

**The finding: on these posts the small model makes relations worse, and the router only limits the damage.** GLiNER + rules alone
is the best system measured here. Sending every post to `qwen2.5:1.5b` drops relation F1 on the same 40 posts from 0.846 to 0.352.
The router sends 35% of them and lands at 0.688, at 40% of the "model on every post" token bill. On the 14 routed posts where the model
ran and the cheap path was wrong, the model got none fully right, so even perfect routing (the oracle row) gains nothing. A router is
worth what the model behind it is worth; with this model the right setting is the model switched off, which is the default.

Every number below is printed by `python scripts/report.py` from
[`evals/results/holdout.json`](evals/results/holdout.json); none is typed by hand.

**Held-out split.** 300 posts, seed 29, from two sentence templates per language that the development split never uses, with
different invented people. Thresholds, aliases and the router come from the development split only (600 posts, seed 11). This first
run was made once, on 2026-12-04, and frozen ([`evals/holdout_first_run/`](evals/holdout_first_run/), `FIRST_RUN.sha256`); CI
replays it from the recorded model answers and must get the same file.

All 300 posts, cheap path:

| System | NER F1 | Relation F1 | Narrative acc. | Posts fully right [95% CI] | Share to the model | Latency p50 / p95, ms |
|---|---|---|---|---|---|---|
| GLiNER + rules | 0.926 | 0.796 | 0.887 | 153 of 300 [0.454, 0.566] | 0.00 | 471 / 851 |

| Per language (300 posts) | uk | ru | en | it | pl |
|---|---|---|---|---|---|
| NER F1 | 0.972 | 0.934 | 0.907 | 0.927 | 0.889 |
| Relation F1 | 0.870 | 0.796 | 0.758 | 0.824 | 0.732 |

**The three systems on the same 40 posts.** The model runs only on a fixed sample, the first 8 posts of each language in the seeded
order, because on this CPU it took 68.5 s per post on average (2740 s for 40 posts). Tokens and cost are per 1000 posts.

| System | NER F1 | Relation F1 | Narrative acc. | Posts fully right [95% CI] | Share to the model | Tokens in / out | $ actual | $ at the reference price 🔒 | Latency p50 / p95, ms |
|---|---|---|---|---|---|---|---|---|---|
| GLiNER + rules | 0.944 | 0.846 | 0.875 | 25 of 40 [0.470, 0.758] | 0.00 | 0 / 0 | 0 | 0 | 470 / 785 |
| Model on every post | 0.940 | 0.352 | 0.750 | 4 of 40 [0.040, 0.231] | 1.00 | 588,750 / 184,850 | 0 | 0.1513 | 50,193 / 149,810 |
| Router + small model | 0.951 | 0.688 | 0.800 | 22 of 40 [0.398, 0.693] | 0.35 | 223,100 / 76,900 | 0 | 0.0607 | 545 / 92,375 |
| Oracle routing (upper bound) | 0.943 | 0.744 | 0.825 | 25 of 40 [0.470, 0.758] | 0.38 | 251,525 / 84,825 | 0 | 0.0676 | 559 / 150,584 |

| Relation F1 on the 40 posts | uk | ru | en | it | pl |
|---|---|---|---|---|---|
| GLiNER + rules | 0.889 | 0.923 | 0.667 | 0.960 | 0.786 |
| Model on every post | 0.250 | 0.500 | 0.200 | 0.421 | 0.400 |
| Router + small model | 0.640 | 0.923 | 0.455 | 0.880 | 0.518 |

NER is close across systems (0.94–0.95); the gap is in relations. The model gave a valid first answer on 30 of 40 posts, needed a
second call on 10, and never failed to answer. 40 posts give wide intervals: the ranking of the cheap path over the model is clear,
the difference between the cheap path and the oracle is not.

**Components, on gold mentions (300 posts).**

| Component | Result |
|---|---|
| Linking to Wikidata, acc@1, KB names only | 0.961 [0.947, 0.972] (932 linkable mentions; NIL kept NIL: 213 of 213) |
| Linking, acc@1, plus 62 aliases mined from dev | 0.999 [0.994, 1.000] (wrong item 1, left NIL 0) |
| Entity resolution, B³ P / R / F1 | 0.969 / 0.996 / 0.982 (56 gold entities, 56 predicted) |
| Entity resolution, pairwise P / R / F1 | 0.946 / 0.998 / 0.971 |
| Entity resolution with KB-only links, B³ F1 | 0.959 |
| Repost detection, P / R (threshold 0.975) | 0.731 / 1.000 (19 of 19 found, 7 false) |
| Router: recall of posts the cheap path gets wrong / precision / AUC | 0.823 / 0.766 / 0.903 (routed 158, cheap path wrong on 147) |

**WikiANN, a public corpus** ([`evals/results/wikiann.json`](evals/results/wikiann.json)). GLiNER multi v2.1 at threshold 0.5,
asked for person, organisation and location, on the first 200 test sentences of each language. Exact span match.

| Language | P | R | F1 | F1 PER | F1 ORG | F1 LOC |
|---|---|---|---|---|---|---|
| uk | 0.595 | 0.634 | 0.614 | 0.750 | 0.489 | 0.588 |
| ru | 0.355 | 0.456 | 0.399 | 0.250 | 0.406 | 0.518 |
| en | 0.608 | 0.590 | 0.599 | 0.698 | 0.462 | 0.547 |
| it | 0.711 | 0.725 | 0.718 | 0.890 | 0.517 | 0.605 |
| pl | 0.696 | 0.723 | 0.709 | 0.772 | 0.535 | 0.771 |

WikiANN scores are far below the synthetic ones: real sentences are harder than the templates. The Russian persons score low for a
reason in the data more than in the model: WikiANN's Russian sentences are often article titles such as «Фамилия , Имя», with the
comma inside the gold span, and GLiNER returns the parts.

**Cost.** Every model call runs on a local Ollama, so the actual cost is $0. To show what the same tokens would cost on a hosted model,
the results also give a reference price set in the evaluation code: claude-haiku-5-5 at $0.10 / $0.50 per million tokens in / out 🔒.
That is a paid service, it is not used, and the price is not checked against a price list here. The free alternative is the local
model this demo runs.

### Since the first run: making the model harmless

The held-out numbers above are frozen and stay as they were. After them, the way a routed post combines the two paths was changed,
chosen on the development split and then checked once on a fresh split, `holdout2` (300 posts, seed 47, new invented people; 16 sampled
texts that also occur in dev or holdout were skipped). `python scripts/merge_study.py` writes
[`evals/results/merge-dev.json`](evals/results/merge-dev.json) and [`merge-holdout2.json`](evals/results/merge-holdout2.json);
`report.py` prints them. Three ways to combine:

* **replace**: the model's extraction instead of the cheap one (the first run).
* **union**: the cheap mentions and relations, plus every model relation whose ends fall on cheap mentions.
* **fill**: the same, but model relations only in sentences where the cheap path found none. This is now the default (`ENTITYGRAPH_MERGE`).

On `holdout2`, 40 posts (8 per language), `qwen2.5:1.5b`, 22 routed:

| System | NER F1 | Rel. P | Rel. R | Rel. F1 | Narrative | Fully right | Share to the model | Routed posts fixed / broken |
|---|---|---|---|---|---|---|---|---|
| GLiNER + rules | 0.944 | 0.842 | 0.810 | 0.826 | 0.875 | 26 of 40 | 0.00 | – |
| Model on every post, replace | 0.897 | 0.432 | 0.240 | 0.309 | 0.700 | 2 of 40 | 1.00 | – |
| Router, replace | 0.914 | 0.730 | 0.582 | 0.648 | 0.750 | 18 of 40 | 0.55 | 1 / 9 |
| Model on every post, union | 0.944 | 0.647 | 0.835 | 0.729 | 0.875 | 13 of 40 | 1.00 | – |
| Router, union | 0.944 | 0.710 | 0.835 | 0.767 | 0.875 | 19 of 40 | 0.55 | 0 / 7 |
| Model on every post, fill | 0.944 | 0.795 | 0.835 | 0.815 | 0.875 | 25 of 40 | 1.00 | – |
| Router, fill | 0.944 | 0.805 | 0.835 | 0.820 | 0.875 | 26 of 40 | 0.55 | 0 / 0 |

**What it shows:** `fill` stops the damage (no routed post broken, against 9 with `replace`) and raises relation recall from 0.810 to
0.835, at the cost of precision; relation F1 stays level with the cheap path (0.820 against 0.826) and no extra post comes out fully
right. On dev the picture is the same (0.712 against 0.713; 18 against 17 fully right). So with this model `fill` is safe but buys
nothing, and the model stays off by default. A stronger model behind the same router and `fill` is the experiment worth running next.
The 40-post samples are small: a difference of one post is noise.

## Run it

```bash
docker compose up -d --wait   # redis, neo4j, api on :8000, celery worker; ready when the query models are loaded
python scripts/e2e_check.py   # one post through API, queue, worker, Neo4j and the GraphRAG query
python scripts/simulate.py    # races, bursts, throughput, five languages, Neo4j/Redis down, the worker killed
```

The first start downloads about 1.6 GB of free models into a volume (service `models`). To reuse a Hugging Face cache already on the
machine, set `ENTITYGRAPH_HF_CACHE=/path/to/huggingface`. The language model is off by default, so posts the router sends to it take
the cheap path and say so. To turn it on: `ENTITYGRAPH_LLM_ENABLED=1 docker compose --profile llm up`, which also starts Ollama
with `qwen2.5:1.5b`.

On a small server set `ENTITYGRAPH_QUERY_ON=worker`: `/query` then runs as a Celery task on the worker (which has the models loaded
anyway, and listens to the `query` queue before the queue of posts), so the API process loads no model. Behind a reverse proxy set
`ENTITYGRAPH_TRUST_PROXY=1`, so that each visitor gets their own rate-limit bucket; the address is then the last `X-Forwarded-For`
entry, the one the proxy wrote. `deploy/deploy_demo.sh` does both and gives every container a hard memory ceiling.

```bash
curl -s localhost:8000/documents -H 'content-type: application/json' \
  -d '{"text": "ЄБРР виділяє кредит Укренерго на ремонт мереж у Львові.", "source": "demo"}'   # lang is detected
curl -s localhost:8000/documents/<id>            # status, entities, relations, path taken, tokens
curl -s localhost:8000/query -H 'content-type: application/json' -d '{"question": "Chi è collegato alla BERS?"}'
curl -s localhost:8000/readyz                    # Redis, Neo4j and the models; 503 until all three are there
```

`lang` may be left out. It is then detected from letters only one language uses and from frequent words; a text that gives too
little to go on (a few Latin names, digits) is refused with 422 and a request to pass `lang`. An answer comes in the language of
the question, with linked entities named by their Wikidata label in that language; the quoted evidence stays as it was written.
A backing service that is down gives 503 with `Retry-After`, never 500.

Without Docker (Python 3.12):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.lock && pip install --no-deps -e .
python scripts/fetch_models.py
python -m pytest -q
python -m entitygraph.train          # thresholds, mined aliases and the router, from the development split only
python evals/wikiann.py --n 200 --threshold 0.5
bash scripts/first_run.sh            # the one look at the held-out split, then replay, then the stack
```

## How it works

```
post ─► API (rate limit per client, idempotent: the id is the hash of the text) ─► Redis queue ─► Celery worker
  worker: repost? (e5 vectors) ─► GLiNER + rules ─► router ─┬─ cheap enough ─────────────────────────────┐
                                                           └─ model: JSON on a schema ⇄ list of problems ─┤
                                    link to Wikidata or resolve against the graph ◄──────────────────────┘
                                    ─► Neo4j: MERGE on natural keys, every edge with its post and sentence
question ─► same NER and linker ─► walk 1–2 hops ─► answer made only of edges, each citing its sentence
```

* **Ontology.** Person, Org, Location and Event entities; Narrative nodes for the claims posts repeat. Four relations with fixed directions:
  LOCATED_IN, AFFILIATED_WITH, INVOLVED_IN, FUNDS. A relation of the wrong types is refused in code, whoever proposed it.
* **The cheap path.** GLiNER multi v2.1 finds the spans; its threshold is fitted on the development split. Rules inside one sentence
  connect them: a person to the next organisation, a place to the nearest organisation before it, a lender to its borrower by
  the preposition before the lender.
* **The router.** A small network in PyTorch: the e5 vector of the post plus 14 signals (how sure GLiNER was, how many entities, how
  many relations the rules found, the language…). It is trained on the development split to predict "the cheap path will get this post
  wrong". Its threshold is set for 90% recall on a validation fold.
* **The model path.** A local `qwen2.5:1.5b` (Apache-2.0) on Ollama, with its output constrained to a JSON schema of closed lists.
  It is shown GLiNER's candidates as hints, and names the ends of a relation by entity text rather than by index. The answer is
  checked: every entity copied verbatim from the post, relations of allowed types, ends that name a listed entity. Some fixes are made
  in code without a second call: a relation written backwards is flipped, and one whose ends allow a single relation type gets that
  type. Anything else goes back to the model with the list of problems, once (two calls at most; the retry at temperature 0.4 with a
  fixed seed, and it stops early if the model repeats the same answer). After that only the valid parts are kept, and a model that
  cannot be reached leaves the cheap result, marked as such. Every answer is
  stored as a cassette keyed by model, prompt version and messages, which is how CI replays it with no model. A cassette is written
  once and atomically: if two runs record the same request, the first answer wins and both use it, so a replay always does what the
  live run did (a model on a CPU does not give the same tokens twice, even with a seed).
* **Combining the model with the cheap path (`ENTITYGRAPH_MERGE`, default `fill`).** The first held-out run replaced the cheap
  extraction with the model's, and lost. Now the model only adds: its relations are mapped onto the cheap mentions and kept only in
  sentences where the cheap path found no relation. `replace` and `union` remain as options; the choice was made on the development
  split and checked on a fresh split (Results).
* **Languages.** Posts and questions may come without `lang`; a rule-based detector decides, or the API asks. Answers are phrased in
  the language of the question.
* **Entity resolution.** Spellings are reduced to a common Latin skeleton: KMU 2010 transliteration for Ukrainian, a table for
  Russian, rules for Polish *cz*, *sz*, *w*, *j*, and stripped case endings. Mentions are compared only within blocks of consonant keys,
  scored by Jaro-Winkler on the skeleton plus e5 cosine, and joined by union-find. A surname after the full name joins it.
* **Linking.** Candidates from exact keys, consonant keys and vector search over a 70-item Wikidata extract. That extract holds 42
  entities used in the posts and 28 real items with similar names placed there as traps. The score mixes string, vector, type and
  context similarity. Below a fitted threshold a mention stays NIL and becomes a new entity in the graph. Aliases are mined from the
  development split and reported separately.
* **Reposts and narratives.** A post whose e5 vector is within a fitted threshold of an earlier one is a duplicate; the store is a Redis
  hash. A narrative is matched by sentence-to-description similarity.
* **Production habits.** Token-bucket rate limit in Redis (Lua), fails open. Idempotent ingest (`SET NX` on the post id, released if the
  broker is down). Celery with `acks_late`, retries with exponential backoff and jitter on transient errors. Graph writes are MERGEs,
  so a retry changes nothing. Prometheus counters and histograms on the API and the worker. Model calls go through a token bucket and
  a semaphore, with retries and backoff.
* **Failure handling.** `/healthz` is liveness; `/readyz` is Redis, Neo4j and the query models, and the compose healthcheck waits
  on it, so `docker compose up --wait` returns when a query is fast. The API loads its models in the background at start (none with `ENTITYGRAPH_QUERY_ON=worker`). The worker loads its models when it starts, not on the first post. Redis or
  Neo4j down gives 503 with `Retry-After`. Inside a task, a dependency that is down (Neo4j, Redis, a timeout) is retried with backoff
  and the connections are rebuilt; any other error fails the post for good and is counted by type. A worker killed mid-post loses
  nothing: the task is acknowledged only when done, and Redis hands it out again after `ENTITYGRAPH_VISIBILITY_TIMEOUT` (900 s by
  default instead of Celery's hour). Input is NFC-normalised, control characters are removed, and a text that is blank after that
  is refused.

## Tested

* 90 tests: transliteration, synthetic data, the model client against a fake Ollama (retry with the list of problems, backoff, salvage,
  cassettes, replay-only, write-once cassettes), linking, resolution and its metrics, the graph twice over (idempotent), GraphRAG
  citations and answers in five languages, the three ways to combine the model, language detection, input cleaning (blank and control
  characters, NFC, prompt-injection text kept as text), readiness, 503 with `Retry-After` when Redis or Neo4j is down, which worker
  errors are retried, the API with a fake Redis (idempotency, broker down, rate limit), `/query` on the worker (503 when the workers
are busy, the broker is down or the graph fails there; no model in the API), the rate limit behind a proxy (a forged
`X-Forwarded-For` entry is ignored), one model load when the worker's warm-up and its first post arrive together, a retry schedule for posts that outlasts a Neo4j restart. Ruff clean.
* **26 injected bugs, 26 caught** (`scripts/mutation_check.py`). Each bug names the test that must fail, and counts as caught only if
  that test fails.
* **On this machine, 2026-12-04:** on empty Redis and Neo4j volumes, `docker compose up --wait` brought every service up healthy
  and `scripts/e2e_check.py` passed (`E2E OK`) in 9 minutes on a CPU shared with other projects: the post queued, processed by the
  worker (EBRD and Lviv linked to Wikidata, a new NIL person), an idempotent re-post, the GraphRAG answer citing «ЄБРР фінансує
  ремонт мереж у Львові.», the FUNDS edge in Neo4j with its sentence, both metrics exporters. The language model was off, so the
  post the router picked kept the cheap result (then `path: heavy_failed`; since 0.2.0 such a post is marked
  `cheap_model_off`). The first query after a start loads GLiNER and e5 into the API and took 83 s here, so the check gives it the
  overall timeout.
* **Simulated from every side, 2026-12-06** (`scripts/simulate.py`, results in
  [`evals/results/simulation.json`](evals/results/simulation.json)): on empty volumes, one worker process, the model off, a CPU shared
  with other projects. All seven scenarios passed:

  | Scenario | What happened |
  |---|---|
  | race: 20 identical posts at once | 1 queued, 19 answered `already_received` with the same id |
  | burst: 40 posts from one client | 21 accepted, 19 refused with 429 |
  | throughput: 30 dev posts | all 30 processed, 110.8 posts a minute, seconds to done p50 6.8 / max 10.4 |
  | languages: one post per language, no `lang` | all 5 detected; EBRD FUNDS Lviv found in all 5; each question answered in its language |
  | Neo4j stopped | `/readyz` and `/query` 503, 3 posts still accepted and held; Neo4j back: all 3 done in 13–22 s |
  | Redis stopped | `/documents` 503, `/healthz` not ok; Redis back: a new post accepted and processed |
  | worker killed holding a post | the post stayed `STARTED`; redelivered after the visibility timeout (150 s here), done 226 s after the kill |

  The first run found two real faults, both fixed: the 503 for a Redis outage closed the client's keep-alive connection (an
  `Exception` handler in Starlette answers and then raises again; the handlers are now per exception class, and the test runs with
  server exceptions raised), and the simulator itself ignored 429 on status polls. A worker kill that lands after the post is already
  finished proves nothing; the scenario now refuses to count it and retries with a longer post.
  Later, CI failed the Neo4j scenario in two of six runs: one post of three ended `FAILURE`. Stopping Neo4j while
  posts were mid-write reproduced it locally once in 72 posts: Celery's full jitter draws each retry wait from zero up to its
  step, so all six retries could fall within seconds, before Neo4j was back. Retries now wait 2, 4, 8 ... 120 s with no jitter
  (8 retries, about 6 minutes), and a test checks the shortest possible schedule.
* **The same seven scenarios in the small-server configuration** (`ENTITYGRAPH_QUERY_ON=worker`, hard memory ceilings, Neo4j heap
  256 MB; [`evals/results/simulation-small-server.json`](evals/results/simulation-small-server.json)) all passed with no container
  killed for memory. Peak resident memory: worker 2856 MB (ceiling 3072), API 139 MB (512), Neo4j 529 MB (768), Redis 12 MB (128),
  about 3.5 GB in all, against about 5.9 GB with the models in the API as well. Throughput in that run (9.3 posts a minute) is not
  comparable with the table above: another project's local language model was using about four CPU cores at the time.
* **The synthetic data is reproducible byte for byte** from its seeds; CI checks it.
* **CI never calls a model** (`ENTITYGRAPH_REPLAY_ONLY=1`). It checks the frozen first held-out run against `FIRST_RUN.sha256`,
  recomputes the held-out results and the merge study on `holdout2` from cassettes and both must match the committed files, runs the
  mutation check, then brings the stack up with `docker compose`, sends one post through it and runs the simulation.

## Limits

* **The posts are synthetic**, written from a few templates per language. The held-out split uses templates the development split
  never saw, but they come from the same author, and real posts are messier. WikiANN is the only outside text measured.
* **Linking and resolution are measured on gold mentions**, so their numbers do not include the NER errors in front of them.
  The full pipeline's errors show in the per-system relation F1 and in the "fully right" count.
* **The Wikidata extract has 70 items.** Real linking against all of Wikidata needs candidate retrieval at another scale.
* **Aliases mined from the development split** help on held-out posts written by the same generator; the results give linking with and
  without them.
* **The model is small**, `qwen2.5:1.5b` on a shared CPU: 68.5 s per post on average, up to 150 s. It lemmatises names, copies
  patterns from the prompt and mistypes relations; the negative result above is about this model, not about routing in general.
  Larger models on the same machine were not used: the ones available there carry non-open licences. A bigger open model would likely
  do better and cost more; that is not measured.
* **The model was measured on 40 posts**, not 300, for time. The intervals in the table show how much that leaves open.
* **The prompt was developed on development posts only** (five versions, `extract-v1` to `extract-v5`); the held-out posts were
  given to the model once, in the frozen run.
* **Language detection is rules, not a model.** On the synthetic posts it is right on 600 of 600 development posts and 299 of 300
  held-out posts; on WikiANN's real fragments, which are often a bare name or title, on 744 of 1000 (uk 157, ru 193, en 193, it 81,
  pl 120 of 200). The word lists were set on the development posts; one Russian holdout error was looked at and a domain word removed
  from the Ukrainian list. That is why a weak guess is refused rather than used: pass `lang` when it is known.
* **Scale.** The repost index and the question's entity lookup read their whole Redis hash or entity list per call: fine for
  thousands of posts, not for millions, where a vector index and a full-text index on names would replace them. One worker process
  runs by default (`ENTITYGRAPH_WORKER_CONCURRENCY`).
* **Celery on Redis** hands out a task again after the visibility timeout, also when it is only waiting for a retry longer than that;
  the work is idempotent, so a second run changes nothing, but it costs time. Keep the timeout above the slowest task.
* **WikiANN's licence is "unknown"** on its dataset card. Its sentences are fetched at run time into a git-ignored folder; only scores
  are committed.
* Plumbing smoke runs of the evaluation script touched the held-out split with offline stand-ins (hashed vectors and a gazetteer
  instead of e5 and GLiNER). Nothing was fitted on them, and they are not reported.

## AI and privacy

* By default no language model is called: posts the router picks take the cheap path, and the result says so. With
  `ENTITYGRAPH_LLM_ENABLED=1` the text of those posts goes to the Ollama server named by `ENTITYGRAPH_OLLAMA_URL`, by default a
  container on the same machine. Nothing is sent to any hosted service.
* The model can be wrong. What it returns is kept only if every entity is written in the post and every relation fits the ontology.
* No real private person is named anywhere: people in the posts are invented, and an invented surname that matched a public
  figure was replaced.

## Data and licences

Code: MIT, © 2026 Mykhailo Zvir. Posts: generated by `src/entitygraph/synth.py` from seeds. Wikidata labels and aliases (CC0) for
the extract in `data/kb/`, fetched on 2026-12-04. Models, used at pinned revisions: GLiNER multi v2.1 (Apache-2.0; not the older
`gliner_multi`, which is CC BY-NC), multilingual-e5-small (MIT), mdeberta-v3-base tokenizer (MIT), qwen2.5:1.5b (Apache-2.0). WikiANN
(Pan et al., 2017; Rahimi et al., 2019): licence unknown, not redistributed. Neo4j Community (GPLv3) and Redis run as images and are not part
of this code.
