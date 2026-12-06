# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""GraphRAG over the entity graph: "who is connected to X, and how do we know?"

The question's entities are found with the same NER, linker and name keys as the documents; the graph is
walked one or two hops from them; the answer is composed from the edges themselves, and every line cites
the document and the sentence the edge was read from. Nothing is generated that is not an edge, so the answer
cannot state a connection the graph does not hold; with no matching entity the answer says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from entitygraph.graph import GraphStore
from entitygraph.translit import name_key

# relation -> (head verb tail, tail verb head), per language of the question
PHRASES: dict[str, dict[str, tuple[str, str]]] = {
    "en": {"LOCATED_IN": ("works or takes place in", "hosts"), "AFFILIATED_WITH": ("is affiliated with", "has as a member"),
           "INVOLVED_IN": ("is involved in", "involves"), "FUNDS": ("funds", "is funded by")},
    "uk": {"LOCATED_IN": ("працює або відбувається в місті", "приймає"), "AFFILIATED_WITH": ("пов'язаний(-а) з", "має серед своїх людей"),
           "INVOLVED_IN": ("бере участь у", "залучає"), "FUNDS": ("фінансує", "отримує фінансування від")},
    "ru": {"LOCATED_IN": ("работает или проходит в городе", "принимает"), "AFFILIATED_WITH": ("связан(а) с", "имеет среди своих людей"),
           "INVOLVED_IN": ("участвует в", "привлекает"), "FUNDS": ("финансирует", "получает финансирование от")},
    "it": {"LOCATED_IN": ("opera o si svolge a", "ospita"), "AFFILIATED_WITH": ("è legato/a a", "conta tra i suoi"),
           "INVOLVED_IN": ("partecipa a", "coinvolge"), "FUNDS": ("finanzia", "è finanziato/a da")},
    "pl": {"LOCATED_IN": ("działa lub odbywa się w", "gości"), "AFFILIATED_WITH": ("jest związany(-a) z", "ma wśród swoich ludzi"),
           "INVOLVED_IN": ("uczestniczy w", "angażuje"), "FUNDS": ("finansuje", "jest finansowany(-a) przez")},
}
MESSAGES = {
    "en": ("No entity of the question is in the graph.", "in the graph, but no relation is recorded.", "source"),
    "uk": ("Жодної сутності з питання в графі немає.", "є в графі, але звʼязків не записано.", "джерело"),
    "ru": ("Ни одной сущности из вопроса в графе нет.", "есть в графе, но связей не записано.", "источник"),
    "it": ("Nessuna entità della domanda è nel grafo.", "nel grafo, ma senza relazioni registrate.", "fonte"),
    "pl": ("Żadnej encji z pytania nie ma w grafie.", "jest w grafie, ale nie zapisano relacji.", "źródło"),
}


@dataclass
class Answer:
    question: str
    focus: list[dict[str, Any]]
    lines: list[dict[str, Any]] = field(default_factory=list)
    lang: str = "en"

    def text(self) -> str:
        none, no_rel, src = MESSAGES.get(self.lang, MESSAGES["en"])
        if not self.focus:
            return none
        if not self.lines:
            return f"{', '.join(f['name'] for f in self.focus)}: {no_rel}"
        return "\n".join(f"{ln['statement']} [{src} {ln['doc_id']}: «{ln['sentence'].strip()}»]" for ln in self.lines)


def ask(store: GraphStore, question: str, focus_names: list[str] | None = None, hops: int = 2, limit: int = 20,
        linker: Any = None, lang: str = "en") -> Answer:
    """``focus_names``: entity names found in the question (by the caller's NER); else every word n-gram is tried."""
    keys: set[str] = set()
    names = focus_names or _ngrams(question)
    for n in names:
        keys.add(name_key(n))
        if linker is not None:
            qid, _ = linker.link(n, None, question)
            if qid:
                keys |= {name_key(x) for x in linker.kb[qid].names}
    lang = lang if lang in PHRASES else "en"

    def name(e: dict[str, Any]) -> str:  # a linked entity is named in the language of the question
        item = linker.kb.get(e.get("qid")) if linker is not None and e.get("qid") else None
        return item.label(lang) if item else e["name"]

    focus = store.find_entities(sorted(keys))
    ans = Answer(question, [{"id": f["id"], "name": name(f), "type": f["type"]} for f in focus], lang=lang)
    seen: set[tuple[str, str, str, str]] = set()
    frontier = [(f["id"], f["name"], 0) for f in ans.focus]
    while frontier and len(ans.lines) < limit:
        eid, ename, depth = frontier.pop(0)
        for e in store.edges(eid):
            other = e["other"]
            key = (eid, e["type"], other["id"], e["doc_id"]) if e["direction"] == "out" else (other["id"], e["type"], eid, e["doc_id"])
            if key in seen:
                continue
            seen.add(key)
            verb = PHRASES[lang][e["type"]][0 if e["direction"] == "out" else 1]
            oname = name(other)
            ans.lines.append({"statement": f"{ename} {verb} {oname}", "type": e["type"], "hop": depth + 1,
                              "doc_id": e["doc_id"], "sentence": e["sentence"], "source": e["doc_source"],
                              "other": other})
            if depth + 1 < hops:
                frontier.append((other["id"], oname, depth + 1))
            if len(ans.lines) >= limit:
                break
    return ans


def _ngrams(text: str, n: int = 4) -> list[str]:
    words = [w.strip("?.,!:;«»\"'()") for w in text.split()]
    words = [w for w in words if w]
    return [" ".join(words[i : i + k]) for k in range(1, n + 1) for i in range(len(words) - k + 1)]


def answer_question(store: GraphStore, linker: Any, ner: Any, question: str, hops: int = 2, lang: str = "en") -> dict[str, Any]:
    """The /query answer as plain data: the same in the API process and in a worker (``ENTITYGRAPH_QUERY_ON=worker``)."""
    names = [m.text for m in ner.predict([question])[0]]
    ans = ask(store, question, names or None, hops=hops, linker=linker, lang=lang)
    return {"focus": ans.focus, "answer": ans.text(), "evidence": ans.lines}
