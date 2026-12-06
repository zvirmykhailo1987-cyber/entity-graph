# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Transliteration and name keys, so that Київ, Киев, Kyiv, Kiev and Kijów meet in one block.

Ukrainian uses the national standard (KMU resolution 55, 2010), Russian a plain scholarly scheme, Polish and
Italian are folded to ASCII. ``skeleton`` then collapses the spellings that differ between schemes (kh/h/ch,
y/i/j, w/v, sz/sh) and strips a few case endings, which is what blocking needs: fast and recall-oriented,
never the final decision.
"""

from __future__ import annotations

import re
import unicodedata

UK = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d", "е": "e", "є": "ie", "ж": "zh", "з": "z",
    "и": "y", "і": "i", "ї": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ь": "", "ю": "iu", "я": "ia", "'": "", "’": "", "ʼ": "",
}
RU = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z", "и": "i",
    "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "",
    "э": "e", "ю": "iu", "я": "ia",
}
# word-initial forms of the national standard
UK_INITIAL = {"є": "ye", "ї": "yi", "й": "y", "ю": "yu", "я": "ya"}
UK_ONLY = set("іїєґ")
RU_ONLY = set("ёыэъ")


def detect_script_lang(text: str) -> str:
    """Rough: 'uk' or 'ru' for Cyrillic (by letters only one of them has), else 'latin'."""
    low = text.lower()
    if any(c in UK_ONLY for c in low):
        return "uk"
    if any(c in RU_ONLY for c in low):
        return "ru"
    if any("а" <= c <= "я" for c in low):
        return "ru"
    return "latin"


def to_latin(text: str, lang: str | None = None) -> str:
    lang = lang or detect_script_lang(text)
    table = UK if lang == "uk" else RU
    out = []
    prev_alpha = False
    for ch in text:
        low = ch.lower()
        rep = UK_INITIAL[low] if lang == "uk" and not prev_alpha and low in UK_INITIAL else table.get(low, UK.get(low, low))
        if ch != low and rep:
            rep = rep[0].upper() + rep[1:]
        out.append(rep)
        prev_alpha = ch.isalpha()
    return fold("".join(out))


def fold(text: str) -> str:
    text = text.replace("ł", "l").replace("Ł", "L")
    norm = unicodedata.normalize("NFKD", text)
    return "".join(c for c in norm if not unicodedata.combining(c))


_ENDINGS = sorted(
    ["owie", "ach", "ami", "iem", "ego", "emu", "ie", "ei", "ii", "om", "ow", "ov", "ev", "iv", "u", "e", "i", "a", "y"],
    key=len,
    reverse=True,
)
_SUBS = [("shch", "sc"), ("szcz", "sc"), ("kh", "h"), ("ch", "h"), ("sz", "sh"), ("cz", "h"), ("ts", "c"),
         ("zh", "z"), ("rz", "z"), ("w", "v"), ("x", "ks"), ("j", "i"), ("y", "i"), ("g", "h"), ("ck", "k"), ("q", "k")]


def name_key(text: str) -> str:
    """Lowercase ASCII, one space between words; the exact-match key."""
    lat = to_latin(text) if any("Ѐ" <= c <= "ӿ" for c in text) else fold(text)
    return re.sub(r"[^a-z0-9]+", " ", lat.lower()).strip()


def skeleton(text: str, strip_endings: bool = True) -> str:
    """Scheme-independent key: Kharkiv/Charków/Kharkov/Харьков -> 'harkiv'-like strings that share a prefix."""
    words = []
    for w in name_key(text).split():
        for a, b in _SUBS:
            w = w.replace(a, b)
        w = re.sub(r"(.)\1+", r"\1", w)  # doubled letters: Odessa/Odesa
        if strip_endings and len(w) > 4:
            for end in _ENDINGS:
                if w.endswith(end) and len(w) - len(end) >= 4:
                    w = w[: -len(end)]
                    break
        words.append(w)
    return " ".join(words)


def consonants(word: str) -> str:
    """First letter plus the following consonants: kyiv/kiev/kijow -> 'kv', kharkiv/charkow -> 'hrkv'."""
    return word[:1] + re.sub(r"[aeiou]", "", word[1:])


def block_keys(text: str) -> set[str]:
    """Blocking keys: the consonant key (four letters at most) of each word longer than two letters, plus initials."""
    sk = skeleton(text, strip_endings=False).split()
    keys = {consonants(w)[:4] for w in sk if len(w) > 2}
    if len(sk) > 1:
        keys.add("#" + "".join(w[0] for w in sk if w))
    if not keys and sk:
        keys.add(sk[0])
    return keys
