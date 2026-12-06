# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Print the README's result tables from evals/results/*.json, so no number in the README is typed by hand.

    python scripts/report.py                 # holdout.json (+ wikiann.json if present)
    python scripts/report.py --file evals/holdout_first_run/holdout.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parents[1]
LANGS = ["uk", "ru", "en", "it", "pl"]
NAMES = {"cheap": "GLiNER + rules (every doc)", "llm": "LLM only (every doc)",
         "routed": "Router + small model", "oracle": "Oracle routing (upper bound)"}


def f(x: Any, d: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def ci(x: Any) -> str:
    return f"[{x[0]:.3f}, {x[1]:.3f}]" if isinstance(x, list | tuple) and len(x) == 2 else ""


def systems_table(systems: dict[str, Any], docs: int, price_model: str) -> list[str]:
    rows = ["| System | NER F1 | Relation F1 | Narrative acc. | Docs fully right | Share to the model | Model failed "
            f"| Tokens in / out per 1000 docs | $ per 1000 docs (actual) | $ per 1000 docs at {price_model} prices "
            "| Latency p50 / p95, ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("cheap", "llm", "routed", "oracle"):
        if k not in systems:
            continue
        s = systems[k]
        p = s["per_1000_docs"]
        ref = next(v for kk, v in p.items() if kk.startswith("cost_usd_if_"))
        t = s.get("_timing", {})
        rows.append(f"| {NAMES[k]} | {f(s['ner']['f1'])} | {f(s['relations']['f1'])} | {f(s['narrative']['accuracy'])} "
                    f"| {s['docs_fully_correct']} of {docs} {ci(s.get('docs_fully_correct_ci95'))} "
                    f"| {f(s['share_to_heavy_model'], 2)} | {s.get('heavy_model_failed', 0)} "
                    f"| {p['tokens_in']:,} / {p['tokens_out']:,} | {p['cost_usd_actual']:.2f} | {ref:.4f} "
                    f"| {f(t.get('latency_ms_p50'), 0)} / {f(t.get('latency_ms_p95'), 0)} |")
    return rows


def by_language(systems: dict[str, Any]) -> list[str]:
    rows = ["| System | " + " | ".join(f"NER F1 {lg}" for lg in LANGS) + " | " + " | ".join(f"Rel. F1 {lg}" for lg in LANGS) + " |",
            "|---|" + "---|" * 10]
    for k in ("cheap", "llm", "routed"):
        if k in systems:
            s = systems[k]
            rows.append(f"| {NAMES[k]} | " + " | ".join(f(s["ner_f1_by_language"].get(lg)) for lg in LANGS) + " | "
                        + " | ".join(f(s["relations_f1_by_language"].get(lg)) for lg in LANGS) + " |")
    return rows


def components(c: dict[str, Any]) -> list[str]:
    lk, la, r, rk, dd, ro = (c["linking_kb_only"], c["linking_with_dev_aliases"], c["resolution"], c["resolution_kb_only_links"],
                             c["dedup"], c["router"])
    return [
        "| Component (on gold mentions) | Result |", "|---|---|",
        f"| Linking to Wikidata, acc@1, KB names only | {f(lk['acc_at_1'])} {ci(lk.get('acc_at_1_ci95'))} "
        f"({lk['linkable_mentions']} linkable mentions; NIL kept NIL: {lk['nil_mentions'] - lk['nil_linked_to_an_item']} of {lk['nil_mentions']}) |",
        f"| Linking, acc@1, plus {la['aliases']} aliases mined from dev | {f(la['acc_at_1'])} {ci(la.get('acc_at_1_ci95'))} "
        f"(wrong item {la['linked_to_wrong_item']}, left NIL {la['linkable_left_nil']}) |",
        f"| Entity resolution, B³ P / R / F1 | {f(r['b3_precision'])} / {f(r['b3_recall'])} / {f(r['b3_f1'])} "
        f"({r['gold_entities']} gold entities, {r['predicted_entities']} predicted) |",
        f"| Entity resolution, pairwise P / R / F1 | {f(r['pairwise_precision'])} / {f(r['pairwise_recall'])} / {f(r['pairwise_f1'])} |",
        f"| Entity resolution with KB-only links, B³ F1 | {f(rk['b3_f1'])} |",
        f"| Repost dedup, P / R (threshold {dd['threshold']}) | {f(dd['precision'])} / {f(dd['recall'])} "
        f"({dd['tp']} of {dd['duplicates']} found, {dd['fp']} false) |",
        f"| Router: recall of docs the cheap path gets wrong / precision / AUC | {f(ro['recall_of_wrong_docs'])} / "
        f"{f(ro['precision'])} / {f(ro['auc'])} (routed {ro['routed']}, cheap wrong {ro['docs_cheap_path_wrong']}) |",
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=Path, default=HOME / "evals" / "results" / "holdout.json")
    a = ap.parse_args()
    r = json.loads(a.file.read_text(encoding="utf-8"))
    price = r["reference_price_usd_per_million_tokens"]["model"]
    print(f"## {a.file.name}: {r['docs']} docs, {r['mentions']} mentions, {r['relations']} relations; "
          f"{r['embedder']}, {r['ner']}, {r['llm']}\n")
    print("\n".join(systems_table(r["systems"], r["docs"], price)) + "\n")
    if "llm_sample" in r:
        sm = r["llm_sample"]
        print(f"### Same systems on the LLM sample ({sm['docs']} docs, {sm['per_language']} per language)\n")
        print("\n".join(systems_table(sm["systems"], sm["docs"], price)) + "\n")
        print("\n".join(by_language(sm["systems"])) + "\n")
    print("\n".join(by_language(r["systems"])) + "\n")
    print("\n".join(components(r["components"])) + "\n")
    llm = r["components"]["llm"]
    print(f"LLM: {llm}\n")
    w = HOME / "evals" / "results" / "wikiann.json"
    if w.exists():
        wk = json.loads(w.read_text(encoding="utf-8"))
        print(f"### WikiANN test, first {wk['n_per_language']} sentences per language, {wk['model']}, threshold {wk['threshold']}\n")
        print("| Language | P | R | F1 | F1 PER | F1 ORG | F1 LOC |\n|---|---|---|---|---|---|---|")
        for lg in LANGS:
            x = wk["languages"][lg]
            print(f"| {lg} | {f(x['precision'])} | {f(x['recall'])} | {f(x['f1'])} | {f(x['by_type']['PER'])} | "
                  f"{f(x['by_type']['ORG'])} | {f(x['by_type']['LOC'])} |")
    labels = {"cheap": "GLiNER + rules", "model_every_post_replace": "Model on every post, replace",
              "router_replace": "Router, replace", "model_every_post_union": "Model on every post, union",
              "router_union": "Router, union", "model_every_post_fill": "Model on every post, fill",
              "router_fill": "Router, fill"}
    for split in ("dev", "holdout2"):
        mp = HOME / "evals" / "results" / f"merge-{split}.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        print(f"\n### Combining the model, {split}: {m['docs']} posts ({m['per_language']} per language), {m['model']}, "
              f"routed {m['routed']}, skipped as seen elsewhere {m.get('skipped_texts_seen_in_another_split', 0)}\n")
        print("| System | NER F1 | Rel. P | Rel. R | Rel. F1 | Narrative | Fully right | Share to the model | Routed posts fixed / broken |")
        print("|---|---|---|---|---|---|---|---|---|")
        for k, v in m["systems"].items():
            fb = f"{v['routed_wrong_made_right']} / {v['routed_right_made_wrong']}" if "routed_wrong_made_right" in v else "–"
            print(f"| {labels.get(k, k)} | {f(v['ner_f1'])} | {f(v['relation_p'])} | {f(v['relation_r'])} | {f(v['relation_f1'])} | "
                  f"{f(v['narrative'])} | {v['fully_right']} of {m['docs']} | {f(v['share_to_model'], 2)} | {fb} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
