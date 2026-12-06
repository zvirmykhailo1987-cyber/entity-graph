# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Which of the five languages a short text is in, without a model.

Letters that only one language uses decide first (Ukrainian і ї є ґ, Russian ы э ъ ё, Polish ą ć ę ł ń ś ź ż);
then frequent function words. Returns the language and a confidence in [0, 1]; ``None`` when the text gives
nothing to go on, and the caller decides what to do then (the API asks for ``lang``).
"""

from __future__ import annotations

import re

from entitygraph.ontology import LANGS

_LETTERS = {
    "uk": set("іїєґІЇЄҐ"),
    "ru": set("ыэъёЫЭЪЁ"),
    "pl": set("ąćęłńśźżĄĆĘŁŃŚŹŻ"),
    "it": set("àèìòùÀÈÌÒÙ"),
}
_WORDS = {
    "uk": {"і", "й", "та", "що", "це", "як", "до", "від", "для", "про", "або", "також", "який", "яка", "які", "через",
           "після", "його", "її", "буде", "було", "хто", "у", "з", "із", "пов'язаний", "де", "чи", "ще", "вже"},
    "ru": {"и", "что", "это", "как", "до", "от", "для", "про", "или", "также", "который", "которая", "которые", "через",
           "после", "его", "ее", "будет", "было", "кто", "связан", "где", "ли", "еще", "уже", "с", "по", "во", "со"},
    "en": {"the", "of", "and", "to", "in", "is", "for", "on", "with", "by", "from", "at", "that", "who", "what",
           "which", "where", "said", "has", "are", "was", "will", "an", "its", "their", "this", "about"},
    "it": {"il", "lo", "la", "gli", "le", "di", "del", "della", "dei", "che", "per", "con", "una", "uno", "un", "è",
           "sono", "nel", "nella", "alla", "chi", "dove", "ha", "ai", "da", "dal", "dalla", "e", "a", "al", "non", "più",
           "anche", "questo", "questa", "secondo", "suo", "sua", "proprio", "tra", "fra", "sul", "sulla", "nei"},
    "pl": {"i", "w", "z", "na", "do", "że", "się", "jest", "dla", "od", "po", "przez", "oraz", "który", "która",
           "które", "kto", "gdzie", "jak", "ze", "we", "o", "czy", "to", "nie"},
}
_CYR = re.compile(r"[Ѐ-ӿ]")
_LAT = re.compile(r"[A-Za-zÀ-ſ]")
_TOKEN = re.compile(r"[\w'’]+", re.UNICODE)


def detect(text: str) -> tuple[str | None, float]:
    cyr, lat = len(_CYR.findall(text)), len(_LAT.findall(text))
    if cyr + lat == 0:
        return None, 0.0
    pool = ("uk", "ru") if cyr >= lat else ("en", "it", "pl")
    tokens = [t.lower().replace("’", "'") for t in _TOKEN.findall(text)]
    # a word with a letter only one language uses counts double; names can carry such letters, so it is not final
    scores = {lang: sum(t in _WORDS[lang] for t in tokens)
              + 2 * sum(any(ch in _LETTERS.get(lang, ()) for ch in t) for t in tokens) for lang in pool}
    if pool[0] == "uk" and cyr >= 12 and not any(ch in _LETTERS["uk"] for ch in text):
        scores["ru"] += 2  # a Ukrainian sentence of this length almost always has one of і ї є ґ
    best = max(pool, key=lambda x: scores[x])
    total = sum(scores.values())
    if total == 0:
        # script alone: Cyrillic without a marker letter leans Russian, Latin without one leans English, weakly
        return ("ru" if pool[0] == "uk" else "en"), 0.3
    conf = scores[best] / total
    return best, round(0.5 + 0.45 * conf, 3)


assert set(_WORDS) == set(LANGS)
