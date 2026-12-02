from __future__ import annotations

import re

from .normalize import normalize_bodo

HALANT = "\u094d"
NUKTA = "\u093c"
ANUSVARA = "\u0902"
CANDRABINDU = "\u0901"
VISARGA = "\u0903"

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_IND_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}

_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}

_CONSONANTS = {
    "क": "k",   "ख": "kh",  "ग": "g",   "घ": "gh",  "ङ": "ng",
    "च": "ch",  "छ": "chh", "ज": "j",   "झ": "jh",  "ञ": "ny",
    "ट": "t",   "ठ": "th",  "ड": "d",   "ढ": "dh",  "ण": "n",
    "त": "t",   "थ": "th",  "द": "d",   "ध": "dh",  "न": "n",
    "प": "p",   "फ": "ph",  "ब": "b",   "भ": "bh",  "म": "m",
    "य": "y",   "र": "r",   "ल": "l",   "व": "w",
    "श": "sh",  "ष": "sh",  "स": "s",   "ह": "h",
    "क़": "q",  "ख़": "kh", "ग़": "gh", "ज़": "z",   "फ़": "f",
    "ड़": "r",  "ढ़": "rh",
}

_LABIALS = {"प", "फ", "ब", "भ", "म"}
_PALATALS = {"च", "छ", "ज", "झ"}
_VELARS = {"क", "ख", "ग", "घ"}


def _tokenize_name(word: str) -> list[dict]:
    tokens: list[dict] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if ch in _CONSONANTS:
            base = ch
            if i + 1 < n and word[i + 1] == NUKTA and (ch + NUKTA) in _CONSONANTS:
                base = ch + NUKTA
                i += 1
            tok = {
                "kind": "C",
                "char": base,
                "rom": _CONSONANTS[base],
                "vowel": None,
                "halant": False,
                "forced": False,
                "nasal": None,
            }
            i += 1
            while i < n:
                nxt = word[i]
                if nxt in _MATRAS:
                    tok["vowel"] = _MATRAS[nxt]
                elif nxt == HALANT:
                    tok["halant"] = True
                elif nxt == "\u02bc":
                    tok["forced"] = True
                elif nxt in (ANUSVARA, CANDRABINDU, VISARGA):
                    tok["nasal"] = nxt
                else:
                    break
                i += 1
            tokens.append(tok)
        elif ch in _IND_VOWELS:
            v = _IND_VOWELS[ch]
            tok = {"kind": "V", "char": ch, "rom": v, "vowel": v, "halant": False, "forced": False, "nasal": None}
            i += 1
            while i < n:
                nxt = word[i]
                if nxt == "\u02bc":
                    i += 1
                elif nxt in (ANUSVARA, CANDRABINDU, VISARGA):
                    tok["nasal"] = nxt
                    i += 1
                else:
                    break
            tokens.append(tok)
        else:
            tokens.append({"kind": "OTHER", "char": ch, "rom": ch, "vowel": None, "halant": False, "forced": False, "nasal": None})
            i += 1
    return tokens


def _will_have_vowel(tokens: list[dict], idx: int) -> bool:
    if idx >= len(tokens) or tokens[idx]["kind"] == "OTHER":
        return False
    t = tokens[idx]
    if t["kind"] == "V":
        return True
    if t["vowel"] is not None or t["forced"] or t["nasal"] is not None:
        return True
    if t["halant"]:
        return _will_have_vowel(tokens, idx + 1)
    is_final = (idx + 1 >= len(tokens)) or (tokens[idx + 1]["kind"] == "OTHER")
    if is_final:
        return idx > 0 and tokens[idx - 1]["kind"] == "C" and tokens[idx - 1]["halant"] and t["char"] in ("र", "ल")
    return True


def transliterate_proper_word(word: str, capitalize: bool = True) -> str:
    """Transliterate an OOV Devanagari name/place into standard English Romanization.

    Examples:
        अन्जय / अंजय -> Anjay
        कमल          -> Kamal
        रमेश         -> Ramesh
        प्रिया        -> Priya
        बिस्वजित     -> Biswajit
        कोकराझार     -> Kokrajhar
        चिरां         -> Chirang
    """
    norm = normalize_bodo(word)
    if not norm or not DEVANAGARI_RE.search(norm):
        return norm

    if "-" in norm:
        return "-".join(transliterate_proper_word(p, capitalize=capitalize) for p in norm.split("-"))

    tokens = _tokenize_name(norm)
    n = len(tokens)

    # Resolve inherent 'a' retention vs. deletion
    for i, tok in enumerate(tokens):
        if tok["kind"] != "C" or tok["vowel"] is not None or tok["halant"]:
            continue
        is_initial = (i == 0) or (tokens[i - 1]["kind"] == "OTHER")
        is_final = (i == n - 1) or (tokens[i + 1]["kind"] == "OTHER")
        prev_is_halant = (i > 0 and tokens[i - 1]["kind"] == "C" and tokens[i - 1]["halant"])

        if tok["forced"] or tok["nasal"] is not None:
            tok["vowel"] = "a"
        elif is_initial and is_final:
            tok["vowel"] = "a"
        elif is_final:
            tok["vowel"] = "a" if (prev_is_halant and tok["char"] in ("र", "ल")) else ""
        elif is_initial:
            tok["vowel"] = "a"
        else:
            prev = tokens[i - 1]
            prev_ended_in_vowel = (
                (prev["kind"] == "V" and prev["nasal"] is None)
                or (prev["kind"] == "C" and bool(prev["vowel"]) and prev["nasal"] is None)
            )
            tok["vowel"] = "" if (prev_ended_in_vowel and _will_have_vowel(tokens, i + 1)) else "a"

    out: list[str] = []
    i = 0
    while i < n:
        tok = tokens[i]
        if tok["kind"] == "OTHER":
            if tok["char"] != "\u02bc":
                out.append(tok["rom"])
            i += 1
            continue

        # Special Indic conjuncts: क्ष -> ksh, ज्ञ -> gy
        if tok["kind"] == "C" and tok["halant"] and i + 1 < n and tokens[i + 1]["kind"] == "C":
            nxt = tokens[i + 1]
            if tok["char"] == "क" and nxt["char"] == "ष":
                out.append("ksh" + (nxt["vowel"] or ""))
                if nxt["nasal"]:
                    out.append(_render_nasal(nxt["nasal"], tokens, i + 1))
                i += 2
                continue
            if tok["char"] == "ज" and nxt["char"] == "ञ":
                out.append("gy" + (nxt["vowel"] or ""))
                if nxt["nasal"]:
                    out.append(_render_nasal(nxt["nasal"], tokens, i + 1))
                i += 2
                continue

        # Homorganic nasal conjuncts: ञ् before च/छ/ज/झ -> n, ङ् before क/ख/ग/घ -> n
        cons = tok["rom"]
        if tok["kind"] == "C" and tok["halant"] and i + 1 < n and tokens[i + 1]["kind"] == "C":
            nxt_c = tokens[i + 1]["char"]
            if (tok["char"] == "ञ" and nxt_c in _PALATALS) or (tok["char"] == "ङ" and nxt_c in _VELARS):
                cons = "n"

        seg = cons if tok["kind"] == "V" else (cons + (tok["vowel"] or ""))
        if tok["nasal"]:
            seg += _render_nasal(tok["nasal"], tokens, i)
        out.append(seg)
        i += 1

    res = "".join(out)
    if capitalize and res:
        res = res[0].upper() + res[1:]
    return res


def _render_nasal(nasal: str, tokens: list[dict], idx: int) -> str:
    if nasal == VISARGA:
        return "h"
    nxt_char = tokens[idx + 1]["char"] if (idx + 1 < len(tokens) and tokens[idx + 1]["kind"] == "C") else None
    if nxt_char is None:
        return "ng" if nasal == ANUSVARA else "n"
    if nxt_char in _LABIALS:
        return "m"
    return "n"


def transliterate_proper_noun(text: str, capitalize: bool = True) -> str:
    """Transliterate a single- or multi-word Devanagari proper noun to English Roman."""
    return " ".join(transliterate_proper_word(w, capitalize=capitalize) for w in text.split())