# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Synthetic multilingual posts with gold entities, relations, Wikidata ids, clusters and narratives.

Everything comes out byte for byte from a seed. The holdout split uses people the development split never
saw and two templates per language that development never saw, so thresholds tuned on development are
tested on surface forms and sentence shapes they were not tuned on. The posts are synthetic: public
organisations, places and events are named, but nothing is claimed about them that is not generic, and
every person is invented.

    python -m entitygraph.synth --split dev --out data/synth/dev.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from entitygraph.gazetteer import (
    FIRST_NAMES,
    LOCATIVE,
    NIL_ORGS,
    PREP_EN,
    PREP_IT,
    PUBLIC,
    SURNAMES,
)
from entitygraph.ontology import LANGS, NARRATIVES

# Templates: text with slots, relations (slot, TYPE, slot). The last two per language are holdout-only.
# Slots: O organisation (any form), OA/OB organisation in all-caps forms only (they do not decline), OF a
# lender (all caps), OR a company that borrows, L city (nominative), LL city with its preposition, LW a sea,
# river or port with its preposition, LN Zaporizhzhia with its preposition, E event, P person, PS surname.
TEMPLATES: dict[str, list[tuple[str, list[tuple[str, str, str]]]]] = {
    "uk": [
        ("{O} відкриває представництво {LL}.", [("O", "LOCATED_IN", "LL")]),
        ("{P} ({O}) коментує ситуацію {LL}.", [("P", "AFFILIATED_WITH", "O")]),
        ("{OF} фінансує ремонт мереж {LL}.", [("OF", "FUNDS", "LL")]),
        ("{OR} отримує кредит від {OF}.", [("OF", "FUNDS", "OR")]),
        ("Тема дня: {E}. {OA} готує окремий звіт.", [("OA", "INVOLVED_IN", "E")]),
        ("{P} ({OA}) бере участь у дискусії «{E}: уроки».", [("P", "AFFILIATED_WITH", "OA"), ("P", "INVOLVED_IN", "E")]),
        ("Місія {OA} працює {LL} вже третій тиждень.", [("OA", "LOCATED_IN", "LL")]),
        ("За даними {OA}, {OB} розширює роботу {LL}.", [("OB", "LOCATED_IN", "LL")]),
        ("{PS} з {OA} зазначає: {OF} виділяє кошти для громад {LL}.", [("P", "AFFILIATED_WITH", "OA"), ("OF", "FUNDS", "LL")]),
    ],
    "ru": [
        ("{O} открывает представительство {LL}.", [("O", "LOCATED_IN", "LL")]),
        ("{P} ({O}) комментирует ситуацию {LL}.", [("P", "AFFILIATED_WITH", "O")]),
        ("{OF} финансирует ремонт сетей {LL}.", [("OF", "FUNDS", "LL")]),
        ("{OR} получает кредит от {OF}.", [("OF", "FUNDS", "OR")]),
        ("Тема дня: {E}. {OA} готовит отдельный отчёт.", [("OA", "INVOLVED_IN", "E")]),
        ("{P} ({OA}) участвует в дискуссии «{E}: уроки».", [("P", "AFFILIATED_WITH", "OA"), ("P", "INVOLVED_IN", "E")]),
        ("Миссия {OA} работает {LL} уже третью неделю.", [("OA", "LOCATED_IN", "LL")]),
        ("По данным {OA}, {OB} расширяет работу {LL}.", [("OB", "LOCATED_IN", "LL")]),
        ("{PS} из {OA} отмечает: {OF} выделяет средства общинам {LL}.", [("P", "AFFILIATED_WITH", "OA"), ("OF", "FUNDS", "LL")]),
    ],
    "en": [
        ("{O} opens an office {LL}.", [("O", "LOCATED_IN", "LL")]),
        ("{P} ({O}) comments on the situation {LL}.", [("P", "AFFILIATED_WITH", "O")]),
        ("{OF} funds the repair of power lines {LL}.", [("OF", "FUNDS", "LL")]),
        ("{OR} receives a loan from {OF}.", [("OF", "FUNDS", "OR")]),
        ("Topic of the day: {E}. {OA} is preparing a separate report.", [("OA", "INVOLVED_IN", "E")]),
        ("{P} of {O} joins the panel \"{E}: lessons\".", [("P", "AFFILIATED_WITH", "O"), ("P", "INVOLVED_IN", "E")]),
        ("The {OA} mission has been working {LL} for three weeks.", [("OA", "LOCATED_IN", "LL")]),
        ("According to {OA}, {OB} is expanding its work {LL}.", [("OB", "LOCATED_IN", "LL")]),
        ("{PS} from {OA} says {OF} is allocating money to communities {LL}.", [("P", "AFFILIATED_WITH", "OA"), ("OF", "FUNDS", "LL")]),
    ],
    "it": [
        ("{O} apre un ufficio {LL}.", [("O", "LOCATED_IN", "LL")]),
        ("{P} ({O}) commenta la situazione {LL}.", [("P", "AFFILIATED_WITH", "O")]),
        ("{OF} finanzia la riparazione delle reti {LL}.", [("OF", "FUNDS", "LL")]),
        ("{OR} riceve un prestito da {OF}.", [("OF", "FUNDS", "OR")]),
        ("Tema del giorno: {E}. {OA} prepara un rapporto a parte.", [("OA", "INVOLVED_IN", "E")]),
        ("{P} di {O} partecipa al panel \"{E}: lezioni\".", [("P", "AFFILIATED_WITH", "O"), ("P", "INVOLVED_IN", "E")]),
        ("La missione {OA} lavora {LL} da tre settimane.", [("OA", "LOCATED_IN", "LL")]),
        ("Secondo {OA}, {OB} amplia il proprio lavoro {LL}.", [("OB", "LOCATED_IN", "LL")]),
        ("{PS} di {OA} afferma che {OF} stanzia fondi per le comunità {LL}.", [("P", "AFFILIATED_WITH", "OA"), ("OF", "FUNDS", "LL")]),
    ],
    "pl": [
        ("{O} otwiera biuro {LL}.", [("O", "LOCATED_IN", "LL")]),
        ("{P} ({O}) komentuje sytuację {LL}.", [("P", "AFFILIATED_WITH", "O")]),
        ("{OF} finansuje naprawę sieci {LL}.", [("OF", "FUNDS", "LL")]),
        ("{OR} otrzymuje kredyt od {OF}.", [("OF", "FUNDS", "OR")]),
        ("Temat dnia: {E}. {OA} przygotowuje osobny raport.", [("OA", "INVOLVED_IN", "E")]),
        ("{P} ({OA}) bierze udział w dyskusji „{E}: lekcje”.", [("P", "AFFILIATED_WITH", "OA"), ("P", "INVOLVED_IN", "E")]),
        ("Misja {OA} pracuje {LL} już trzeci tydzień.", [("OA", "LOCATED_IN", "LL")]),
        ("Według {OA} {OB} rozszerza działalność {LL}.", [("OB", "LOCATED_IN", "LL")]),
        ("{PS} z {OA} zaznacza, że {OF} przeznacza środki dla gmin {LL}.", [("P", "AFFILIATED_WITH", "OA"), ("OF", "FUNDS", "LL")]),
    ],
}
HOLDOUT_ONLY = 2

# One claim per narrative and language; some name a place, none says anything about a named organisation.
CLAIMS: dict[str, dict[str, str]] = {
    "grain_blocked": {
        "uk": "Пишуть, що вивіз зерна {LW} повністю зупинено.", "ru": "Пишут, что вывоз зерна {LW} полностью остановлен.",
        "en": "Posts claim grain exports {LW} have completely stopped.", "it": "Si legge che l'export di grano {LW} è del tutto fermo.",
        "pl": "Piszą, że eksport zboża {LW} został całkowicie wstrzymany.",
    },
    "aid_stolen": {
        "uk": "Знову ширять чутки, що гуманітарку перепродують на ринках.", "ru": "Снова ходят слухи, что гуманитарку перепродают на рынках.",
        "en": "Rumours again say humanitarian aid is being resold at markets.", "it": "Girano di nuovo voci che gli aiuti umanitari vengano rivenduti al mercato.",
        "pl": "Znów krążą plotki, że pomoc humanitarna jest odsprzedawana na targach.",
    },
    "grid_collapse": {
        "uk": "Кажуть, що енергосистема цієї зими точно не витримає.", "ru": "Говорят, что энергосистема этой зимой точно не выдержит.",
        "en": "People say the power grid will surely not survive this winter.", "it": "Dicono che quest'inverno la rete elettrica non reggerà.",
        "pl": "Mówią, że tej zimy sieć energetyczna na pewno nie wytrzyma.",
    },
    "nuclear_risk": {
        "uk": "У мережі пишуть, що витік радіації {LN} неминучий.", "ru": "В сети пишут, что утечка радиации {LN} неизбежна.",
        "en": "Online posts say a radiation leak {LN} is imminent.", "it": "In rete si scrive che una fuga radioattiva {LN} è imminente.",
        "pl": "W sieci piszą, że wyciek promieniowania {LN} jest nieunikniony.",
    },
}
FILLERS: dict[str, list[str]] = {
    "uk": ["Деталі згодом.", "Слідкуйте за оновленнями.", "Джерело — офіційний канал."],
    "ru": ["Подробности позже.", "Следите за обновлениями.", "Источник — официальный канал."],
    "en": ["More details later.", "Stay tuned for updates.", "Source: official channel."],
    "it": ["Dettagli a seguire.", "Restate aggiornati.", "Fonte: canale ufficiale."],
    "pl": ["Szczegóły wkrótce.", "Śledźcie aktualizacje.", "Źródło: oficjalny kanał."],
}
REPOST = ["RT: ", "Repost: ", "🔁 ", ">> "]

UK_PL = {
    "а": "a", "б": "b", "в": "w", "г": "h", "ґ": "g", "д": "d", "е": "e", "є": "je", "ж": "ż", "з": "z", "и": "y",
    "і": "i", "ї": "ji", "й": "j", "к": "k", "л": "ł", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "у": "u", "ф": "f", "х": "ch", "ц": "c", "ч": "cz", "ш": "sz", "щ": "szcz", "ь": "", "ю": "ju", "я": "ja",
}
UK_EN = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d", "е": "e", "є": "ie", "ж": "zh", "з": "z", "и": "y",
    "і": "i", "ї": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ь": "", "ю": "iu", "я": "ia",
}
UK_EN_INITIAL = {"є": "ye", "ї": "yi", "й": "y", "ю": "yu", "я": "ya"}


def _tr(word: str, table: dict[str, str], initial: dict[str, str] | None = None) -> str:
    out = []
    for i, ch in enumerate(word):
        low = ch.lower()
        rep = (initial or {}).get(low) if i == 0 and initial else None
        rep = rep if rep is not None else table.get(low, low)
        out.append(rep[:1].upper() + rep[1:] if ch != low and rep else rep)
    return "".join(out)


def _ru_surname(s: str) -> str:
    return s.replace("і", "и").replace("ї", "и").replace("є", "е")


@dataclass
class Person:
    pid: str
    forms: dict[str, tuple[str, str]]  # lang -> (full name, surname)


def make_people(rng: random.Random, n: int, offset: int) -> list[Person]:
    firsts = list(FIRST_NAMES)
    pairs = [(f, s) for f in firsts for s in SURNAMES]
    rng.shuffle(pairs)
    used_surnames: set[str] = set()
    people: list[Person] = []
    for f, s in pairs:
        if s in used_surnames:
            continue
        used_surnames.add(s)
        ru_first, pl_first = FIRST_NAMES[f]
        en_first, en_last = _tr(f, UK_EN, UK_EN_INITIAL), _tr(s, UK_EN, UK_EN_INITIAL)
        pl_last = _tr(s, UK_PL)
        forms = {
            "uk": (f"{f} {s}", s), "ru": (f"{ru_first} {_ru_surname(s)}", _ru_surname(s)),
            "en": (f"{en_first} {en_last}", en_last), "it": (f"{en_first} {en_last}", en_last),
            "pl": (f"{pl_first} {pl_last}", pl_last),
        }
        people.append(Person(f"person:{offset + len(people):03d}", forms))
        if len(people) == n:
            break
    return people


@dataclass
class Builder:
    text: str = ""
    mentions: list[dict] = field(default_factory=list)

    def add(self, s: str) -> None:
        self.text += s

    def mention(self, s: str, etype: str, qid: str | None, cluster: str) -> int:
        start = len(self.text)
        self.text += s
        self.mentions.append({"start": start, "end": len(self.text), "text": s, "type": etype, "qid": qid, "cluster": cluster})
        return len(self.mentions) - 1


LENDERS = {"ebrd", "eib", "imf", "eu"}
BORROWERS = {"uz", "naftogaz", "ukrenergo"}
WATER = {"black_sea", "danube", "odesa", "mykolaiv"}


def _orgs(slot: str, lang: str) -> list[tuple[str, str | None, list[str]]]:
    abbr_only = slot in ("OA", "OB", "OF")
    out = []
    for key, (qid, etype, forms) in PUBLIC.items():
        if etype != "Org" or (slot == "OF" and key not in LENDERS) or (slot == "OR" and key not in BORROWERS):
            continue
        fs = [f for f in forms[lang] if not abbr_only or f.isupper()]
        if fs:
            out.append((f"wd:{qid}", qid, fs))
    for key, forms in NIL_ORGS.items():
        if slot in ("O", "OR"):
            out.append((f"nil:org:{key}", None, forms[lang]))
    return out


def _render_sentence(rng: random.Random, b: Builder, lang: str, tpl: str, rels: list[tuple[str, str, str]],
                     person: Person, gold_rels: list[dict]) -> None:
    slots: dict[str, int] = {}
    used: set[str] = set()
    sent_start = len(b.text)
    for part in re.split(r"(\{[A-Z]+\})", tpl):
        m = re.fullmatch(r"\{([A-Z]+)\}", part)
        if not m:
            b.add(part)
            continue
        slot = m.group(1)
        if slot in ("O", "OA", "OB", "OF", "OR"):
            cands = [c for c in _orgs(slot, lang) if c[0] not in used]
            cluster, qid, forms = rng.choice(cands)
            used.add(cluster)
            slots[slot] = b.mention(rng.choice(forms), "Org", qid, cluster)
        elif slot in ("L", "LL", "LW", "LN"):
            pool = WATER if slot == "LW" else {"zaporizhzhia"} if slot == "LN" else {
                k for k, v in PUBLIC.items() if v[1] == "Location" and k not in ("black_sea", "danube")}
            cands = [k for k in sorted(pool) if f"wd:{PUBLIC[k][0]}" not in used]
            key = rng.choice(cands)
            qid = PUBLIC[key][0]
            used.add(f"wd:{qid}")
            if slot != "L":
                if lang in LOCATIVE[key]:
                    prep, form = LOCATIVE[key][lang]
                elif lang == "en":
                    prep, form = PREP_EN.get(key, "in"), rng.choice(PUBLIC[key][2]["en"])
                else:
                    prep, form = PREP_IT.get(key, "a"), rng.choice(PUBLIC[key][2]["it"])
                    if key == "black_sea":
                        form = "mar Nero"
                b.add(prep + " ")
            else:
                form = rng.choice(PUBLIC[key][2][lang])
            slots[slot] = b.mention(form, "Location", qid, f"wd:{qid}")
        elif slot == "E":
            key = rng.choice([k for k, v in PUBLIC.items() if v[1] == "Event"])
            qid = PUBLIC[key][0]
            slots[slot] = b.mention(rng.choice(PUBLIC[key][2][lang]), "Event", qid, f"wd:{qid}")
        elif slot in ("P", "PS"):
            full, surname = person.forms[lang]
            slots["P"] = b.mention(full if slot == "P" else surname, "Person", None, person.pid)
    sentence = b.text[sent_start:]
    for head, rtype, tail in rels:
        gold_rels.append({"head": slots[head], "tail": slots[tail], "type": rtype, "sentence": sentence})


def generate(split: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    people = make_people(random.Random(seed * 7919), 10, PEOPLE_OFFSET.get(split, 200))
    docs: list[dict] = []
    for i in range(n):
        lang = LANGS[i % len(LANGS)]
        if docs and rng.random() < 0.07:  # a repost of an earlier post in the same language
            src = rng.choice([d for d in docs if d["lang"] == lang] or docs)
            prefix = rng.choice(REPOST)
            mentions = [{**m, "start": m["start"] + len(prefix), "end": m["end"] + len(prefix)} for m in src["mentions"]]
            rels = [dict(r) for r in src["relations"]]
            docs.append({**src, "id": f"{split}-{i:05d}", "text": prefix + src["text"], "mentions": mentions,
                         "relations": rels, "dup_of": src["id"]})
            continue
        tpls = TEMPLATES[lang] if split != "dev" else TEMPLATES[lang][:-HOLDOUT_ONLY]
        person = rng.choice(people)
        b, rels = Builder(), []
        n_sent = rng.choices([1, 2, 3], weights=[3, 4, 2])[0]
        narrative = None
        for k in range(n_sent):
            if k:
                b.add(" ")
            if narrative is None and rng.random() < 0.25:
                narrative = rng.choice(sorted(NARRATIVES))
                _render_sentence(rng, b, lang, CLAIMS[narrative][lang], [], person, rels)
            else:
                tpl, trels = rng.choice(tpls)
                _render_sentence(rng, b, lang, tpl, trels, person, rels)
        if rng.random() < 0.3:
            b.add(" " + rng.choice(FILLERS[lang]))
        docs.append({"id": f"{split}-{i:05d}", "lang": lang, "text": b.text, "mentions": b.mentions,
                     "relations": rels, "narrative": narrative, "dup_of": None})
    return docs


# holdout2 was added on 2026-12-06, after the first held-out run, to test a design change on posts nobody had seen:
# same holdout templates, a new seed and a third set of invented people.
SPLITS = {"dev": (600, 11), "holdout": (300, 29), "holdout2": (300, 47)}
PEOPLE_OFFSET = {"dev": 0, "holdout": 100, "holdout2": 200}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=sorted(SPLITS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="fail if the file on disk differs from a fresh generation")
    a = ap.parse_args(argv)
    n, seed = SPLITS[a.split]
    body = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in generate(a.split, n, seed))
    if a.check:
        same = a.out.exists() and a.out.read_text(encoding="utf-8") == body
        print(f"{a.out}: {'identical' if same else 'DIFFERS'}")
        return 0 if same else 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(body, encoding="utf-8", newline="\n")
    print(f"{n} docs -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
