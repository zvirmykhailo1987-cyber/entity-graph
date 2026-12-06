# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Push the running stack from every side and write what happened to evals/results/simulation.json.

    docker compose up -d --wait
    python scripts/simulate.py [--api http://localhost:8000] [--docs 30] [--no-chaos]

Scenarios, in order:
  race        20 identical posts at once: exactly one is queued, the rest get the same id
  burst       40 different posts from one client as fast as possible: the token bucket lets the burst through, then 429
  throughput  N development posts queued at once: time until every one is processed, latency per post
  languages   one post per language without ``lang``: detected, processed; a question per language answered in it
  neo4j_down  Neo4j stopped: posts are still accepted and wait, /readyz and /query say 503; Neo4j back: all processed
  redis_down  Redis stopped: /documents says 503, /healthz says not ok; Redis back: posts accepted again
  worker_kill the worker killed in the middle of a post: after restart the post is processed (acks_late + visibility
              timeout; run the stack with ENTITYGRAPH_VISIBILITY_TIMEOUT=150 for this to finish in minutes)

The chaos scenarios stop and start containers of this compose project only.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

HOME = Path(__file__).resolve().parents[1]
OUT = HOME / "evals" / "results" / "simulation.json"
QUESTIONS = {"uk": "Хто пов'язаний з ЄБРР?", "ru": "Кто связан с ЕБРР?", "en": "Who is connected to EBRD?",
             "it": "Chi è collegato alla BERS?", "pl": "Kto jest powiązany z EBOR?"}
VERBS = {"uk": "фінансує", "ru": "финансирует", "en": "funds", "it": "finanzia", "pl": "finansuje"}
LANG_POSTS = {
    "uk": "ЄБРР фінансує ремонт мереж у Львові.",
    "ru": "ЕБРР финансирует ремонт сетей во Львове.",
    "en": "The EBRD funds the repair of networks in Lviv.",
    "it": "La BERS finanzia la riparazione delle reti a Leopoli.",
    "pl": "EBOR finansuje naprawę sieci we Lwowie.",
}


class Polite(httpx.HTTPTransport):
    """A client that honours 429: waits Retry-After and sends again, as a well-behaved caller would. The race and
    burst scenarios use a plain client, because the 429s are what they measure."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        for _ in range(60):
            resp = super().handle_request(request)
            if resp.status_code != 429:
                return resp
            resp.read()
            resp.close()
            time.sleep(float(resp.headers.get("Retry-After", "1")))
        return resp


def compose(*args: str) -> None:
    subprocess.run(["docker", "compose", *args], cwd=HOME, check=True, capture_output=True, timeout=300)


def wait_done(c: httpx.Client, ids: list[str], timeout: float) -> dict[str, tuple[str, float]]:
    """id -> (final state, seconds from now until it was seen final)."""
    t0, done = time.time(), {}
    while len(done) < len(ids) and time.time() - t0 < timeout:
        for i in ids:
            if i in done:
                continue
            try:
                s = c.get(f"/documents/{i}").json().get("state")
            except (httpx.HTTPError, ValueError):
                continue
            if s in ("SUCCESS", "FAILURE"):
                done[i] = (s, time.time() - t0)
        time.sleep(0.5)
    return done


def wait_for(fn: Any, timeout: float, step: float = 2.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if fn():
                return True
        except httpx.HTTPError:
            pass
        time.sleep(step)
    return False


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1) if xs else 0.0


def race(c: httpx.Client, run: str) -> dict[str, Any]:
    body = {"text": f"ЄБРР фінансує ремонт мереж у Львові. Перевірка {run}.", "lang": "uk", "source": f"race{run}"}
    with cf.ThreadPoolExecutor(20) as ex:
        rs = list(ex.map(lambda _: c.post("/documents", json=body), range(20)))
    statuses = [r.json().get("status") for r in rs if r.status_code == 202]
    ids = {r.json().get("id") for r in rs if r.status_code == 202}
    ok = statuses.count("queued") == 1 and len(ids) == 1 and len(statuses) == 20
    return {"ok": ok, "requests": 20, "queued": statuses.count("queued"), "already_received": statuses.count("already_received"),
            "distinct_ids": len(ids), "ids": sorted(ids)}


def burst(c: httpx.Client, run: str, n: int = 40) -> dict[str, Any]:
    with cf.ThreadPoolExecutor(20) as ex:
        rs = list(ex.map(lambda i: c.post("/documents", json={"text": f"Burst {run} post {i}: Kyiv.", "lang": "en",
                                                               "source": f"burst{run}"}), range(n)))
    codes = [r.status_code for r in rs]
    accepted = codes.count(202)
    ok = codes.count(429) > 0 and 15 <= accepted <= 30 and set(codes) <= {202, 429}
    return {"ok": ok, "requests": n, "accepted": accepted, "refused_429": codes.count(429),
            "ids": [r.json()["id"] for r in rs if r.status_code == 202]}


def throughput(c: httpx.Client, run: str, n: int) -> dict[str, Any]:
    rows = [json.loads(x) for x in (HOME / "data" / "synth" / "dev.jsonl").read_text(encoding="utf-8").splitlines()][:n]
    ids, t0 = [], time.time()
    for r in rows:
        while True:  # stay under the rate limit: a 429 is a signal to wait, as a polite client would
            resp = c.post("/documents", json={"text": r["text"], "lang": r["lang"], "source": f"tp{run}"})
            if resp.status_code != 429:
                break
            time.sleep(float(resp.headers.get("Retry-After", "1")))
        ids.append(resp.json()["id"])
    queued_s = time.time() - t0
    done = wait_done(c, ids, timeout=60 + 30 * n)
    lat = [t for s, t in done.values() if s == "SUCCESS"]
    total = time.time() - t0
    results = [c.get(f"/documents/{i}").json().get("result", {}) for i in ids]
    paths: dict[str, int] = {}
    for res in results:
        paths[res.get("path", "?")] = paths.get(res.get("path", "?"), 0) + 1
    ok = len(lat) == n
    return {"ok": ok, "docs": n, "succeeded": len(lat), "failed": sum(1 for s, _ in done.values() if s == "FAILURE"),
            "queue_seconds": round(queued_s, 1), "wall_seconds": round(total, 1),
            "docs_per_minute": round(60 * len(lat) / total, 1) if total else 0,
            "seconds_until_done_p50": pct(lat, 0.5), "seconds_until_done_max": pct(lat, 1.0), "paths": paths}


def languages(c: httpx.Client, run: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ids = {}
    for lang, text in LANG_POSTS.items():
        r = c.post("/documents", json={"text": text, "source": f"lang{run}"}).json()
        out[lang] = {"detected": r.get("lang")}
        ids[lang] = r["id"]
    done = wait_done(c, list(ids.values()), timeout=600)
    for lang, i in ids.items():
        res = c.get(f"/documents/{i}").json().get("result", {})
        rels = {(x["head_id"], x["type"], x["tail_id"]) for x in res.get("relations", [])}
        out[lang]["state"] = done.get(i, ("TIMEOUT", 0))[0]
        out[lang]["ebrd_funds_lviv"] = ("wd:Q488981", "FUNDS", "wd:Q36036") in rels
        q = c.post("/query", json={"question": QUESTIONS[lang]}, timeout=300).json()
        out[lang]["answer_lang"] = q.get("lang")
        out[lang]["answer_in_language"] = VERBS[lang] in q.get("answer", "")
        out[lang]["answer_first_line"] = q.get("answer", "").split("\n")[0][:160]
    ok = all(v["detected"] == k and v["state"] == "SUCCESS" and v["answer_in_language"] for k, v in out.items())
    linked = sum(v["ebrd_funds_lviv"] for v in out.values())
    return {"ok": ok, "ebrd_funds_lviv_found_in": f"{linked} of 5", "per_language": out}


def neo4j_down(c: httpx.Client, run: str) -> dict[str, Any]:
    compose("stop", "neo4j")
    try:
        readyz = c.get("/readyz").status_code
        query = c.post("/query", json={"question": "Who is connected to EBRD?"}, timeout=120).status_code
        posts = [c.post("/documents", json={"text": f"NATO opens an office in Kyiv, case {run} {i}.", "lang": "en",
                                            "source": f"neo{run}"}) for i in range(3)]
        accepted = [p.status_code for p in posts]
        ids = [p.json()["id"] for p in posts if p.status_code == 202]
        time.sleep(15)
        waiting = [c.get(f"/documents/{i}").json()["state"] for i in ids]
    finally:
        compose("start", "neo4j")
    done = wait_done(c, ids, timeout=600)
    back = wait_for(lambda: c.get("/readyz").status_code == 200, 300)
    ok = (readyz == 503 and query == 503 and accepted == [202] * 3 and all(s != "SUCCESS" for s in waiting)
          and all(s == "SUCCESS" for s, _ in done.values()) and len(done) == 3 and back)
    return {"ok": ok, "readyz_while_down": readyz, "query_while_down": query, "posts_accepted_while_down": accepted,
            "states_after_15s_down": waiting, "states_after_restart": [s for s, _ in done.values()],
            "seconds_to_finish_after_restart": [round(t, 1) for _, t in done.values()], "ready_again": back}


def redis_down(c: httpx.Client, run: str) -> dict[str, Any]:
    compose("stop", "redis")
    try:
        time.sleep(2)
        ingest = c.post("/documents", json={"text": f"Redis outage {run}: Lviv.", "lang": "en"}).status_code
        health = c.get("/healthz").json()
    finally:
        compose("start", "redis")
    back = wait_for(lambda: c.get("/healthz").json().get("ok") is True, 120)
    after = c.post("/documents", json={"text": f"Redis back {run}: Lviv.", "lang": "en", "source": f"red{run}"})
    done = wait_done(c, [after.json()["id"]], 600) if after.status_code == 202 else {}
    ok = ingest == 503 and health.get("ok") is False and back and after.status_code == 202 and \
        all(s == "SUCCESS" for s, _ in done.values())
    return {"ok": ok, "ingest_while_down": ingest, "healthz_while_down": health, "healthy_again": back,
            "post_after_restart": after.status_code, "processed_after_restart": [s for s, _ in done.values()]}


def worker_kill(c: httpx.Client, run: str, visibility: float) -> dict[str, Any]:
    """Kill the worker while it holds a post. A post that is already finished when the kill lands proves nothing, so
    that attempt is not counted and the next one uses a longer post (more sentences, slower to process)."""
    sentence = "Червоний Хрест відкриває офіс у Києві, а ЄБРР фінансує ремонт мереж у Львові. "
    attempts = []
    for k, reps in enumerate((8, 25, 55)):
        text = f"Випадок {run}-{k}. " + sentence * reps
        r = c.post("/documents", json={"text": text[:4900], "lang": "uk", "source": f"kill{run}"}).json()
        t0 = time.time()
        while time.time() - t0 < 60 and c.get(f"/documents/{r['id']}").json()["state"] not in ("STARTED", "SUCCESS"):
            time.sleep(0.1)
        state_at_kill = c.get(f"/documents/{r['id']}").json()["state"]
        compose("kill", "worker")
        after_kill = c.get(f"/documents/{r['id']}").json()["state"]
        compose("start", "worker")
        if after_kill == "SUCCESS":  # finished before the kill: not a test of redelivery
            attempts.append({"chars": len(text[:4900]), "finished_before_kill": True})
            wait_for(lambda: c.get("/readyz").status_code == 200, 120)
            continue
        done = wait_done(c, [r["id"]], timeout=visibility + 600)
        state = done.get(r["id"], ("TIMEOUT", 0))
        attempts.append({"chars": len(text[:4900]), "finished_before_kill": False})
        return {"ok": state[0] == "SUCCESS", "state_at_kill": state_at_kill, "state_right_after_kill": after_kill,
                "final": state[0], "seconds_after_kill": round(state[1], 1), "visibility_timeout_s": visibility,
                "attempts": attempts}
    return {"ok": False, "error": "every post finished before the kill landed; nothing was tested", "attempts": attempts}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--docs", type=int, default=30)
    ap.add_argument("--no-chaos", action="store_true")
    ap.add_argument("--visibility", type=float, default=150, help="the ENTITYGRAPH_VISIBILITY_TIMEOUT the stack runs with")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    run = secrets.token_hex(3)
    raw = httpx.Client(base_url=a.api, timeout=60)
    c = httpx.Client(base_url=a.api, timeout=60, transport=Polite())
    if not wait_for(lambda: c.get("/readyz").status_code == 200, 600, 5):
        print("the stack is not ready", file=sys.stderr)
        return 2
    plan = [("race", lambda: race(raw, run)), ("burst", lambda: burst(raw, run)),
            ("throughput", lambda: throughput(c, run, a.docs)), ("languages", lambda: languages(c, run))]
    if not a.no_chaos:
        plan += [("neo4j_down", lambda: neo4j_down(c, run)), ("redis_down", lambda: redis_down(c, run)),
                 ("worker_kill", lambda: worker_kill(c, run, a.visibility))]
    only = set(filter(None, a.only.split(",")))
    out: dict[str, Any] = {"run": run, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "scenarios": {}}
    if only and OUT.exists():  # rerun some scenarios: keep the others from the last full run, and say which were rerun
        prev = json.loads(OUT.read_text(encoding="utf-8"))
        out = {**prev, "scenarios": dict(prev.get("scenarios", {}))}
        out.setdefault("rerun", []).append({"run": run, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "scenarios": sorted(only)})
    for name, fn in plan:
        if only and name not in only:
            continue
        t0 = time.time()
        if name == "burst":  # the race spent the bucket; let it refill (burst 20 at 5 per second)
            time.sleep(6)
        if name == "throughput":  # let the burst drain first, so that the numbers are this scenario's own
            wait_done(c, out["scenarios"].get("burst", {}).get("ids", []), 1800)
        try:
            res = fn()
        except Exception as e:  # a scenario that crashes is a failed scenario, and the others still run
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        res["seconds"] = round(time.time() - t0, 1)
        out["scenarios"][name] = res
        print(f"{'PASS' if res['ok'] else 'FAIL'}  {name}  {json.dumps({k: v for k, v in res.items() if k not in ('ids', 'per_language')}, ensure_ascii=False)[:300]}", flush=True)
    out["all_ok"] = all(s["ok"] for s in out["scenarios"].values())
    for s in out["scenarios"].values():
        s.pop("ids", None)
    lat = out["scenarios"].get("throughput", {})
    if lat:
        out["note"] = "one worker process (concurrency 1) on a CPU shared with other projects; the model switched off"
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{'ALL PASS' if out['all_ok'] else 'SOME FAILED'} -> {OUT}")
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
