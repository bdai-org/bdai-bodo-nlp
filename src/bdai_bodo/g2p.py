import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

HALANT = "\u094d"
NUKTA = "\u093c"
ANUSVARA = "\u0902"
CANDRABINDU = "\u0901"
VISARGA = "\u0903"
APOSTROPHES = {"'", "\u02bc", "\u2019", "\u2018"}

# Value can be an IPA string (legacy format) or {"ipa": "...", "roman": "..."}
LexiconEntry = Union[str, Dict[str, str]]
LexiconMap = Dict[str, LexiconEntry]

INDEPENDENT_VOWELS: Dict[str, str] = {
    "अ": "ɔ", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ए": "e", "ऐ": "ɯi", "ओ": "ɯ", "औ": "ɯu", "ऑ": "ɔ", "ऍ": "e",
}

MATRAS: Dict[str, str] = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
    "ृ": "ri", "े": "e", "ै": "ɯi", "ो": "ɯ", "ौ": "ɯu", "ॉ": "ɔ", "ॅ": "e",
}

CONSONANTS_IPA: Dict[str, str] = {
    "क": "k",   "ख": "kʰ",  "ग": "g",   "घ": "gʱ",  "ङ": "ŋ",
    "च": "tʃ",  "छ": "tʃʰ", "ज": "z",   "झ": "dʒʱ", "ञ": "ɲ",
    "ट": "ʈ",   "ठ": "ʈʰ",  "ड": "ɖ",   "ढ": "ɖʱ",  "ण": "ɳ",
    "त": "t",   "थ": "tʰ",  "द": "d",   "ध": "dʱ",  "न": "n",
    "प": "p",   "फ": "pʰ",  "ब": "b",   "भ": "bʱ",  "म": "m",
    "य": "j",   "र": "r",   "ल": "l",   "व": "w",
    "श": "ʃ",   "ष": "ʃ",   "स": "s",   "ह": "h",
    "क़": "q",  "ख़": "x",  "ग़": "ɣ",  "ज़": "z",   "फ़": "f",
    "ड़": "ɽ",  "ढ़": "ɽʱ",
}

CONSONANTS_ROMAN: Dict[str, str] = {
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

DEFAULT_LEXICON: LexiconMap = {
    "फंबाय": {"ipa": "pʰɔŋbai", "roman": "phongbai"},
    "फटो": {"ipa": "pʰɔto", "roman": "photo"},
    "रेडिओ": {"ipa": "redio", "roman": "radio"},
    "बोड़ो": {"ipa": "bɔɽo", "roman": "bodo"},
    "अगरि": {"ipa": "ɔgɔri", "roman": "ogori"},
    "अगरू": {"ipa": "ɔgɔru", "roman": "ogoru"},
    "अबथार": {"ipa": "ɔbɔtʰar", "roman": "obothar"},
    "असमीया": {"ipa": "ɔsɔmija", "roman": "osomiya"},
}

# ==============================================================================
# POS-Aware Constants: Indeclinable Shield & 4-Rank Slot Ordering
# ==============================================================================
INDECLINABLE_POS: Set[str] = {
    "preposition", "postposition", "conjunction",
    "interjection", "exclamation", "particle",
}

# Free Bodo महरथि (postpositions, conjunctions, interjections, discourse particles)
# Shielded from false affix peeling (e.g. नाथाय != ना+थाय, थाखाय != था+खाय, एबा != ए+बा)
INDECLINABLE_SHIELD: Set[str] = {
    # Conjunctions (दाजाब / दानख' / रुजु महरथि)
    "आरो", "एबा", "नाथाय", "थेवबो", "दि", "मानोना", "बेनिफ्राय", "बेनिखायनो",
    "नङाबा", "नङाब्ला", "होमब्ला", "होमब्लासो", "जेरै", "एरै", "बिदि", "जाहाथे",
    "अब्ला", "अब्लाबो", "जेब्ला", "माब्ला",
    # Postpositions (सोदोब उन महरथि)
    "थाखाय", "बादि", "बायदि", "फ्राय", "सिम", "अनगायै", "लोगोसे",
    "गेजेराव", "सायाव", "सिङाव", "सिगाङाव", "उनाव", "खाथियाव", "फारसे",
    # Interjections, vocatives & replicatives (सानबोलाउरि / बिमोखाउ / सोमोन्दो / फिन)
    "हाबाब", "हाब", "आहा", "इस", "उस", "आय\u02bc", "आव\u02bc", "सि",
    "ऐ", "यै", "नै", "ओइ", "हे", "औ", "अहो", "नामा", "ना", "दाबि", "नङा", "नंगौ",
    # Frozen pronominal adverbs
    "बेयाव", "बैयाव", "बेवहा", "बेवहाय", "बैयावहाय", "बबेयाव", "जेराव",
    "मैया", "दिनै", "गाबोन", "दानो", "दाहाय", "अराय", "दा",
}

# Monotonic right-to-left peeling order: 0 (outermost) -> 3 (innermost)
SLOT_LAYER_RANK: Dict[str, int] = {
    "enclitic": 0,
    "outer_inflectional": 1,
    "derivational": 2,
    "inner_verbal": 3,
}

# Verified Bodo CVC/CCVC suffixes carrying internal inherent /ɔ/
DEFAULT_CVC_SCHWA_SUFFIXES: Set[str] = {
    "खन", "खर", "ख्रब", "जब", "थ्रम", "दब", "ब्रब", "सन", "हर",
}

# Verified un-halanted cluster suffixes pronounced with consonant cluster /dl/
DEFAULT_SPECIAL_CLUSTER_SUFFIXES: Dict[str, str] = {
    "दला": "द्ला",
    "दलाब": "द्लाब",
    "दलुन": "द्लुन",
}

DEFAULT_G2P_SUFFIXES: Set[str] = {
    "अन", "ख\u02bc", "खं", "खन", "खर", "ख्रब", "ख्ल", "खा", "खां",
    "खान्दा", "खोन्दा", "खाय", "खार", "खाव", "ख्राव", "ख्लाब", "ख्लाय",
    "खो", "ख्लोब", "खु", "ख्रुब", "खे", "ख्लें", "ख्रेब", "ख्रेम",
    "ग\u02bc", "गा", "गार", "ग्रा", "ग्रां", "ग्लां", "ग्लाय", "गोदाव",
    "ग्रोम", "ग्लुं", "ग्लि", "गेब", "ग्लेब", "ग्लेम", "जब", "जाब",
    "ज्रां", "ज्राब", "ज्लाय", "जोब", "ज्रिद", "जेन", "थ\u02bc", "थ्र",
    "थ्रम", "थाब", "थाय", "थार", "थारमार", "थाव", "थों", "थोंसै",
    "थ्रोद", "थुम", "थि", "थे", "द\u02bc", "दब", "दाव", "द्राय",
    "दला", "द्ला", "दलाब", "द्लाब", "दो", "दिं", "दलुन", "द्लुन",
    "ना", "नां", "नानै", "नाय", "फ्लं", "फा", "फाय", "फ्लां", "फ्राम",
    "फ्ला", "फ्लाय", "फ्लाव", "फ्लोम", "फिन", "फ्ले", "फु", "फुं", "फ्रु",
    "ब्र", "ब्रब", "बा", "ब्ला", "बाय", "बाव", "ब्राम", "ब्रोम", "बो",
    "ब्रुं", "ब्लां", "मार", "मारनो", "ल\u02bc", "ला", "लां", "लु", "लै",
    "स\u02bc", "सन", "स्र", "सा", "साब", "सार", "साव", "स्रा", "स्राउ",
    "स्रां", "स्लाय", "सोम", "स्रोद", "सि", "सिन", "सिनथार", "सिम", "स्लिं",
    "स्लिब", "स्लिम", "सुला", "सुलि", "सेब", "सेम", "हर", "हां", "हाब",
    "हाय", "हो", "हे", "है",
}

GRAMMATICAL_OUTER_SUFFIXES: Set[str] = {
    "नो", "गोन", "गौ", "गौमोन", "दों", "दोंमोन", "मोन", "सै", "साय",
    "नायसै", "गासिनो", "लिया", "आखै", "आखैमोन", "आखिसै", "आमोन", "आसै",
    "खौ", "जों", "नि", "निफ्राय", "हा", "नियाव", "नाव", "न्याव",
    "आव", "याव", "वाव", "फोर", "फ्रा", "फोरा", "सोर", "थां",
    "बायमोन", "नायमोन", "ख्रुइ", "खुइ", "खै", "नांगौ", "नांगौमोन",
    "नांगोन", "हागौ", "हागौमोन", "ब्लाबो", "बाबो", "मोनब्ला", "ब्लामोन",
    "आसिम", "जासिम", "सान्दि", "जासे", "सो", "थ\u02bc", "ल\u02bc", "बो",
}

# Matra/glide surface realizations of vowel-initial suffixes
# Tuple format: (surface_ending, canonical_suffix_key, requires_stem_vowel, allows_ng_sandhi)
_MATRA_SUFFIX_RULES: List[Tuple[str, str, bool, bool]] = [
    ("याखैमोन", "आखैमोन", True, False),
    ("वाखैमोन", "आखैमोन", True, False),
    ("ाखैमोन", "आखैमोन", False, True),
    ("याखिसै", "आखिसै", True, False),
    ("वाखिसै", "आखिसै", True, False),
    ("ाखिसै", "आखिसै", False, True),
    ("यामोन", "आमोन", True, False),
    ("वामोन", "आमोन", True, False),
    ("ामोन", "आमोन", False, True),
    ("यासिम", "आसिम", True, False),
    ("वासिम", "आसिम", True, False),
    ("ासिम", "आसिम", False, True),
    ("यासै", "आसै", True, False),
    ("वासै", "आसै", True, False),
    ("ासै", "आसै", False, True),
    ("याखै", "आखै", True, False),
    ("वाखै", "आखै", True, False),
    ("ाखै", "आखै", False, True),
    ("ियारि", "आरि", False, False),
    ("यारि", "आरि", True, False),
    ("ारि", "आरि", False, True),
    ("यैनो", "ओइनो", True, False),
    ("ैनो", "ओइनो", False, True),
    ("याव", "आव", True, False),
    ("वाव", "आव", True, False),
    ("ाव", "आव", False, True),
    ("ाय", "आय", False, False),
    ("यै", "ओइ", True, False),
    ("वै", "ओइ", True, False),   # Adverbial glide after उ/औ-final stems (गोजौवै, गोलाउवै)
    ("ै", "ओइ", False, True),
    ("यो", "ओ", True, False),
    ("ो", "ओ", False, True),
    ("या", "आ", True, False),
    ("वा", "आ", True, False),
    ("ा", "आ", False, True),
]

BODO_CARDINAL_NUMERALS: Set[str] = {
    "से", "नै", "थाम", "ब्रै", "बा", "द\u02bc", "द", "स्नि", "दाइन", "गु", "जि",
    "जिसे", "जिनै", "जिथाम", "जिब्रै", "जिबा", "जिद\u02bc", "जिस्नि", "जिदाइन", "जिगु",
    "नैजि", "नैजिसे", "नैजिनै", "थामजि", "ब्रैजि", "बाजि", "द\u02bcजि", "स्निजि",
    "दाइनजि", "गुजि", "सेजौ", "नैजौ", "थामजौ", "ब्रैजौ", "बाजौ",
    "द\u02bcजौ", "दजौ", "स्निजौ", "दाइनजौ", "गुजौ", "रोजा",
}

# ==============================================================================
# Bodo Numeral & Scale Parser (0 to Trillions, Indian & International)
# ==============================================================================
_BODO_DIGITS: Dict[str, int] = {
    "से": 1, "नै": 2, "थाम": 3, "ब्रै": 4, "बा": 5,
    "द\u02bc": 6, "द": 6, "स्नि": 7, "दाइन": 8, "गु": 9,
}

_BODO_SCALES: Dict[str, Tuple[int, str, str]] = {
    "जौ": (100, "hundred", "base"),
    "रोजा": (1_000, "thousand", "base"),
    "अजुद": (10_000, "ten thousand", "indian"),
    "लाख": (100_000, "lakh", "indian"),
    "मिलियन": (1_000_000, "million", "international"),
    "कौटि": (10_000_000, "crore", "indian"),
    "कोटि": (10_000_000, "crore", "indian"),
    "कौति": (10_000_000, "crore", "indian"),
    "खौथि": (10_000_000, "crore", "indian"),
    "अरब": (1_000_000_000, "arab", "indian"),
    "बिलियन": (1_000_000_000, "billion", "international"),
    "ट्रिलियन": (1_000_000_000_000, "trillion", "international"),
    "त्रिलियन": (1_000_000_000_000, "trillion", "international"),
    "थ्रिलियन": (1_000_000_000_000, "trillion", "international"),
}

_SORTED_SCALES: List[str] = sorted(_BODO_SCALES.keys(), key=len, reverse=True)
_SORTED_DIGITS: List[str] = sorted(_BODO_DIGITS.keys(), key=len, reverse=True)

_EN_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_ORDINAL_IRREG = {
    "one": "first", "two": "second", "three": "third", "five": "fifth",
    "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}


def _int_to_en_words(n: int, indian_style: bool = False) -> str:
    if n < 0:
        return "minus " + _int_to_en_words(-n, indian_style=indian_style)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS[t] if r == 0 else f"{_EN_TENS[t]}-{_EN_ONES[r]}"
    if n < 1_000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES[h]} hundred" if r == 0 else f"{_EN_ONES[h]} hundred {_int_to_en_words(r, indian_style)}"

    units = (
        [(1_000_000_000, "arab"), (10_000_000, "crore"), (100_000, "lakh"), (1_000, "thousand")]
        if indian_style
        else [(1_000_000_000_000, "trillion"), (1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")]
    )
    parts: List[str] = []
    rem = n
    for val, label in units:
        if rem >= val:
            q, rem = divmod(rem, val)
            parts.append(f"{_int_to_en_words(q, indian_style)} {label}")
    if rem:
        parts.append(_int_to_en_words(rem, indian_style))
    return " ".join(parts)


def _int_to_en_ordinal_short(n: int) -> str:
    suf = "th" if 10 <= (n % 100) <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n:,}{suf}"


def _en_words_to_ordinal(words: str) -> str:
    if not words:
        return ""
    sep = "-" if "-" in words.split()[-1] else " "
    if sep == "-":
        head, tail = words.rsplit("-", 1)
    elif " " in words:
        head, tail = words.rsplit(" ", 1)
    else:
        head, tail = "", words

    if tail in _EN_ORDINAL_IRREG:
        ord_tail = _EN_ORDINAL_IRREG[tail]
    elif tail.endswith("y"):
        ord_tail = tail[:-1] + "ieth"
    else:
        ord_tail = tail + "th"
    return f"{head}{sep}{ord_tail}" if head else ord_tail


def _parse_sub_hundred(tok: str) -> Optional[int]:
    t = tok.replace("-", "")
    if not t:
        return None
    if t in ("लाथिख\u02bc", "लाथिख"):
        return 0
    if t in _BODO_DIGITS:
        return _BODO_DIGITS[t]
    if t == "जि":
        return 10
    if t.startswith("जि"):
        rem = t[2:]
        return 10 + _BODO_DIGITS[rem] if rem in _BODO_DIGITS else None
    for d_str in _SORTED_DIGITS:
        d_val = _BODO_DIGITS[d_str]
        if d_val < 2 or not t.startswith(d_str):
            continue
        rem = t[len(d_str):]
        if rem == "जि":
            return d_val * 10
        if rem.startswith("जि") and rem[2:] in _BODO_DIGITS:
            return d_val * 10 + _BODO_DIGITS[rem[2:]]
    return None


def _parse_sub_thousand(tok: str) -> Optional[int]:
    t = tok.replace("-", "")
    sub = _parse_sub_hundred(t)
    if sub is not None:
        return sub
    if t == "जौ":
        return 100
    if t.startswith("जौ"):
        rem = t[2:]
        return _BODO_DIGITS[rem] * 100 if rem in _BODO_DIGITS else None
    if "जौ" in t:
        left, right = t.split("जौ", 1)
        if left in _BODO_DIGITS:
            base = _BODO_DIGITS[left] * 100
            if not right:
                return base
            r_val = _parse_sub_hundred(right)
            if r_val is not None and r_val > 0:
                return base + r_val
    return None


def _parse_single_numeral_token(tok: str) -> Optional[Tuple[int, str]]:
    t = tok.replace("-", "")
    if not t:
        return None
    sub_k = _parse_sub_thousand(t)
    if sub_k is not None:
        return sub_k, "base"
    for sc in _SORTED_SCALES:
        if sc == "जौ":
            continue
        sc_val, _, sc_sys = _BODO_SCALES[sc]
        if t == sc:
            return sc_val, sc_sys
        if t.endswith(sc) and len(t) > len(sc):
            m_val = _parse_sub_thousand(t[: -len(sc)])
            if m_val is not None and m_val > 0:
                return m_val * sc_val, sc_sys
        if t.startswith(sc) and len(t) > len(sc):
            right = t[len(sc):]
            if right in _BODO_DIGITS:
                return _BODO_DIGITS[right] * sc_val, sc_sys
    return None


def is_bodo_numeral(word: str) -> bool:
    w = normalize_bodo(word)
    return bool(w and " " not in w and _parse_single_numeral_token(w) is not None)


def parse_bodo_numeral(
    text: str,
    prefix_inventory: Optional["PrefixInventory"] = None,
) -> Optional[Dict[str, Any]]:
    norm = normalize_bodo(text)
    if not norm:
        return None
    if norm == "गिबि":
        return {
            "text": norm, "value": 1, "formatted": "1", "ordinal": True,
            "classifier": None, "en_words": "first", "en_ordinal": "1st", "scale_system": "base",
        }
    tokens = [t for t in norm.split() if t]
    if not tokens:
        return None

    ordinal = False
    if tokens[-1].endswith("थि") and len(tokens[-1]) > 2:
        cand_last = tokens[-1][:-2]
        if _parse_single_numeral_token(cand_last) is not None or cand_last in _BODO_SCALES:
            tokens[-1] = cand_last
            ordinal = True

    classifier: Optional[str] = None
    pinv = prefix_inventory or get_default_prefix_inventory()
    if len(tokens) == 1 and _parse_single_numeral_token(tokens[0]) is None:
        t0 = tokens[0]
        for pref in pinv._sorted_surfaces:
            if len(t0) <= len(pref) or not t0.startswith(pref):
                continue
            if "numeral_definitive" not in pinv.categories_for_surface(pref):
                continue
            rem = t0[len(pref):]
            if _parse_single_numeral_token(rem) is not None:
                classifier = pref
                tokens[0] = rem
                break

    total, current, scale_system = 0, 0, "base"
    for tok in tokens:
        t = tok.replace("-", "")
        if t in _BODO_SCALES:
            sc_val, _, sc_sys = _BODO_SCALES[t]
            if sc_sys != "base":
                scale_system = sc_sys
            if sc_val == 100:
                current = (current if current > 0 else 1) * 100
            else:
                total += (current if current > 0 else 1) * sc_val
                current = 0
            continue
        parsed_tok = _parse_single_numeral_token(t)
        if parsed_tok is None:
            return None
        val, sys_tag = parsed_tok
        if sys_tag != "base":
            scale_system = sys_tag
        if val >= 1_000:
            total += (current * val) if current > 0 else val
            current = 0
        else:
            current += val

    final_val = total + current
    en_card = _int_to_en_words(final_val, indian_style=(scale_system == "indian"))
    en_out = _en_words_to_ordinal(en_card) if ordinal else en_card
    return {
        "text": norm, "value": final_val, "formatted": f"{final_val:,}",
        "ordinal": ordinal, "classifier": classifier, "en_words": en_out,
        "en_ordinal": _int_to_en_ordinal_short(final_val) if ordinal else None,
        "scale_system": scale_system,
    }


_DEFAULT_PREFIX_FALLBACK: List[Dict[str, Any]] = [
    {"prefix": "दा", "category": "negative_imperative", "applies_to": ["verb"], "result_pos": "verb", "slot_layer": "outer_inflectional", "vowel_harmony": None, "surface_forms": ["दा"], "ipa": "da", "r": ["da", "daa"], "e": ["negative imperative verbal prefix ('do not ...')"], "b": ["खावलायनाय महराव बादा होनो सिगां दाजाबदा"]},
    {"prefix": "अना", "category": "negative", "applies_to": ["noun", "adjective", "adverb"], "result_pos": "same", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["अना"], "ipa": "ɔna", "r": ["ona", "onaa"], "e": ["negative prefix ('no, not, lacking')"], "b": ["नङा एबा हामा बुजायग्रा सिगां बासेब"]},
    {"prefix": "सा", "category": "numeral_definitive", "applies_to": ["numeral"], "result_pos": "numeral", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["सा"], "ipa": "sa", "r": ["sa", "saa"], "e": ["numeral definitive for persons"], "b": ["मानसि साननो अनजिमा फोरमायथिग्रा सोदोब"]},
    {"prefix": "मा", "category": "numeral_definitive", "applies_to": ["numeral"], "result_pos": "numeral", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["मा"], "ipa": "ma", "r": ["ma", "maa"], "e": ["numeral definitive for animals/non-human beings"], "b": ["गुबुन जिउ जुनाद साननो अनजिमा फोरमायथिग्रा सोदोब"]},
    {"prefix": "मोन", "category": "numeral_definitive", "applies_to": ["numeral"], "result_pos": "numeral", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["मोन"], "ipa": "mɯn", "r": ["mwn"], "e": ["general numeral definitive"], "b": ["गेजेरारि जिराद साननो अनजिमा फोरमायथिग्रा सोदोब"]},
    {"prefix": "गां", "category": "numeral_definitive", "applies_to": ["numeral"], "result_pos": "numeral", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["गां"], "ipa": "gaŋ", "r": ["gang", "gaang"], "e": ["numeral definitive for flat/wide objects"], "b": ["गुवार जिराद साननो अनजिमा फोरमायथिग्रा सोदोब"]},
    {"prefix": "गं", "category": "numeral_definitive", "applies_to": ["numeral"], "result_pos": "numeral", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["गं"], "ipa": "gɔŋ", "r": ["gong"], "e": ["numeral definitive for houses/large solid objects"], "b": ["गोरा गिदिर मुवा साननो अनजिमा फोरमायथिग्रा सोदोब"]},
    {"prefix": "फां", "category": "numeral_definitive", "applies_to": ["numeral"], "result_pos": "numeral", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["फां"], "ipa": "pʰaŋ", "r": ["phang", "phaang"], "e": ["numeral definitive for trees"], "b": ["बिफां बायदिखौ साननो अनजिमा फोरमायथिग्रा सोदोब"]},
    {"prefix": "थाइ", "category": "numeral_definitive", "applies_to": ["numeral"], "result_pos": "numeral", "slot_layer": "derivational", "vowel_harmony": None, "surface_forms": ["थाइ", "थाय"], "ipa": "tʰai", "r": ["thai", "thaai"], "e": ["numeral definitive for fruits and rupees"], "b": ["फिथाइ बादि जिराद साननो अनजिमा फोरमायथिग्रा सोदोब"]},
    {"prefix": "फो", "category": "causative", "applies_to": ["verb"], "result_pos": "verb", "slot_layer": "derivational", "vowel_harmony": "ɯ", "surface_forms": ["फो"], "ipa": "pʰɯ", "r": ["phw"], "e": ["causative verbal prefix"], "b": ["मालायखौ मावहोग्रा सिगां बासेब"]},
    {"prefix": "फु", "category": "causative", "applies_to": ["verb"], "result_pos": "verb", "slot_layer": "derivational", "vowel_harmony": "u", "surface_forms": ["फु"], "ipa": "pʰu", "r": ["phu"], "e": ["causative verbal prefix (harmonic /u/)"], "b": ["मावहोग्रा सिगां बासेब"]},
    {"prefix": "फे", "category": "causative", "applies_to": ["verb"], "result_pos": "verb", "slot_layer": "derivational", "vowel_harmony": "e", "surface_forms": ["फे"], "ipa": "pʰe", "r": ["phe"], "e": ["causative verbal prefix (harmonic /e/)"], "b": ["मावहोग्रा सिगां बासेब"]},
    {"prefix": "गो", "category": "derivational_adjectival", "applies_to": ["verb", "adjective"], "result_pos": "adjective", "slot_layer": "derivational", "vowel_harmony": "ɯ", "surface_forms": ["गो"], "ipa": "gɯ", "r": ["gw"], "e": ["productive adjectival prefix"], "b": ["थाइलालि (बिगुन) सोदोब दानो सिगां दाजाबदा"]},
    {"prefix": "गु", "category": "derivational_adjectival", "applies_to": ["verb", "adjective"], "result_pos": "adjective", "slot_layer": "derivational", "vowel_harmony": "u", "surface_forms": ["गु"], "ipa": "gu", "r": ["gu"], "e": ["adjectival prefix (harmonic /u/)"], "b": ["थाइलालि (बिगुन) सोदोब दानो सिगां दाजाबदा"]},
    {"prefix": "गे", "category": "derivational_adjectival", "applies_to": ["verb", "adjective"], "result_pos": "adjective", "slot_layer": "derivational", "vowel_harmony": "e", "surface_forms": ["गे"], "ipa": "ge", "r": ["ge"], "e": ["adjectival prefix (harmonic /e/)"], "b": ["थाइलालि (बिगुन) सोदोब दानो सिगां दाजाबदा"]},
]

_G2P_SCHWA_SAFE_PREFIX_CATEGORIES: Set[str] = {
    "negative_imperative", "negative", "derivational_positional", "numeral_definitive",
}

_FALLBACK_PREFIX_CATEGORIES: Set[str] = {
    "negative_imperative", "negative",
}


@dataclass
class Token:
    kind: str  # "C", "V", "OTHER"
    char: str
    ipa: str
    roman: str
    vowel: Optional[str] = None
    forced_inherent: bool = False
    halant: bool = False
    nasal: Optional[str] = None


# ==============================================================================
# Suffix & Prefix Inventory Loaders (POS-Aware & Slot-Ordered)
# ==============================================================================
def _find_json_file(candidates: Sequence[str]) -> Optional[Path]:
    base_dir = Path(__file__).resolve().parent
    repo_morph = base_dir.parents[1] / "data" / "morphology" if len(base_dir.parents) >= 2 else None
    search_dirs = [
        *([repo_morph] if repo_morph is not None else []),
        Path("data") / "morphology",
        base_dir / "data_json", base_dir / "bihung_json", base_dir,
        Path("data_json"), Path("bihung_json"), Path("."),
    ]
    for directory in search_dirs:
        if not directory.exists():
            continue
        for name in candidates:
            p = directory / name
            if p.is_file():
                return p
    return None


def _infer_suffix_rank(rec: Dict[str, Any], surface: str) -> int:
    layer = rec.get("slot_layer")
    if layer in SLOT_LAYER_RANK:
        return SLOT_LAYER_RANK[layer]
    cat = str(rec.get("category") or "")
    if cat in ("enclitic_inclusive", "enclitic_exclusive", "enclitic_emphatic",
               "enclitic_discourse", "particle_focus", "interrogative_particle", "vocative_calling"):
        return 0
    if surface in {"बो", "ल\u02bc", "सो", "थ\u02bc", "लै"} and rec.get("homonym") in (None, 1):
        return 0
    if cat.startswith(("case_", "tense_", "mood_", "negative_verbal", "clause_", "nominal_plural", "pronoun_plural", "nonfinite_")):
        return 1
    if surface in GRAMMATICAL_OUTER_SUFFIXES:
        return 1
    if cat.startswith(("derivational_", "degree_", "numeral_", "feminine_", "pronoun_honorific", "distributive")):
        return 2
    return 3


def _norm_pos_set(pos: Optional[Union[str, Iterable[str]]]) -> Set[str]:
    if not pos:
        return set()
    if isinstance(pos, str):
        return {pos.strip().lower()} if pos.strip() else set()
    return {str(p).strip().lower() for p in pos if str(p).strip()}


def _pos_compatible(applies_to: Sequence[str], stem_pos: Set[str]) -> bool:
    if not stem_pos or not applies_to:
        return True
    allowed = {p.lower() for p in applies_to}
    return ("any" in allowed) or bool(allowed & stem_pos)


def _advance_pos(current_pos: Set[str], result_pos: Any) -> Set[str]:
    if not result_pos or result_pos == "same":
        return set(current_pos)
    return _norm_pos_set(result_pos)


def _first_vowel_of_stem(stem: str) -> Optional[str]:
    toks = _resolve_simple_tokens(stem)
    for t in toks:
        if t.kind == "V":
            return t.vowel
        if t.kind == "C" and t.vowel:
            return t.vowel
    return None


class SuffixInventory:
    """Loaded POS-aware Bodo suffix inventory for G2P and 4-layer morphological decomposition."""

    def __init__(self, records: Optional[List[Dict[str, Any]]] = None) -> None:
        self.records: List[Dict[str, Any]] = records or []
        self.by_surface: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.by_canonical: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.surface_ranks: Dict[str, Set[int]] = defaultdict(set)
        self.g2p_suffixes: Set[str] = set(DEFAULT_G2P_SUFFIXES) | set(GRAMMATICAL_OUTER_SUFFIXES)
        self.cvc_schwa_suffixes: Set[str] = set(DEFAULT_CVC_SCHWA_SUFFIXES)
        self.special_cluster_suffixes: Dict[str, str] = dict(DEFAULT_SPECIAL_CLUSTER_SUFFIXES)
        self._sorted_g2p_suffixes: List[str] = []
        self._sorted_decomp_surfaces: List[str] = []
        self._rebuild()

    def _rebuild(self) -> None:
        self.by_surface.clear()
        self.by_canonical.clear()
        self.surface_ranks.clear()

        for rec in self.records:
            canon = normalize_bodo(str(rec.get("suffix", "")))
            if canon:
                self.by_canonical[canon].append(rec)

            surfaces = rec.get("surface_forms") or []
            if not surfaces and canon:
                surfaces = [canon] + [normalize_bodo(v) for v in rec.get("variants", [])]

            for sf in surfaces:
                norm_sf = normalize_bodo(str(sf))
                if not norm_sf:
                    continue
                self.by_surface[norm_sf].append(rec)
                self.surface_ranks[norm_sf].add(_infer_suffix_rank(rec, norm_sf))
                if norm_sf[0] in CONSONANTS_IPA or norm_sf == "अन":
                    self.g2p_suffixes.add(norm_sf)

            ipa = str(rec.get("ipa", ""))
            if (
                canon
                and canon[0] in CONSONANTS_IPA
                and "ɔ" in ipa
                and not ipa.endswith("ɔ")
                and not any(m in canon for m in list(MATRAS) + [ANUSVARA])
            ):
                self.cvc_schwa_suffixes.add(canon)

        self._sorted_g2p_suffixes = sorted(self.g2p_suffixes, key=len, reverse=True)

        matra_rule_endings = {rule[0] for rule in _MATRA_SUFFIX_RULES}
        decomp_set: Set[str] = set()
        for sf in self.by_surface:
            if not sf or sf[0] in MATRAS or sf in matra_rule_endings or sf == "फोरा":
                continue
            if len(sf) >= 2 or sf in ("आ", "ओ", "इ"):
                decomp_set.add(sf)
        if not decomp_set:
            decomp_set = set(DEFAULT_G2P_SUFFIXES) | set(GRAMMATICAL_OUTER_SUFFIXES)
        self._sorted_decomp_surfaces = sorted(decomp_set, key=len, reverse=True)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "SuffixInventory":
        p = Path(path)
        with p.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("suffixes"), list):
            records = data["suffixes"]
        elif isinstance(data, list):
            records = data
        else:
            raise ValueError(f"Unsupported suffix JSON structure in {p}")
        return cls(records)

    def ranks_for_surface(self, surface: str, canonical_override: Optional[str] = None) -> Set[int]:
        norm_sf = normalize_bodo(surface)
        ranks = set(self.surface_ranks.get(norm_sf, set()))
        if not ranks and canonical_override:
            canon = normalize_bodo(canonical_override)
            ranks = {_infer_suffix_rank(r, canon) for r in self.by_canonical.get(canon, [])}
        if not ranks:
            if norm_sf in {"बो", "ल\u02bc", "सो", "थ\u02bc", "लै"}:
                return {0}
            if norm_sf in GRAMMATICAL_OUTER_SUFFIXES or canonical_override in {
                "आ", "ओ", "आव", "आखै", "आखैमोन", "आखिसै", "आमोन", "आसै", "आसिम",
            }:
                return {1}
            if canonical_override in {"ओइ", "आरि"}:
                return {1, 2}
            return {3}
        return ranks

    def is_compatible_with_pos(
        self,
        surface: str,
        stem_pos: Set[str],
        canonical_override: Optional[str] = None,
    ) -> bool:
        if not stem_pos:
            return True
        norm_sf = normalize_bodo(surface)
        recs = self.by_surface.get(norm_sf, [])
        if not recs and canonical_override:
            recs = self.by_canonical.get(normalize_bodo(canonical_override), [])
        if not recs:
            return True
        return any(_pos_compatible(r.get("applies_to", ["any"]), stem_pos) for r in recs)

    def _select_records(
        self,
        surface: str,
        canonical_override: Optional[str] = None,
        stem_pos: Optional[Union[str, Iterable[str]]] = None,
        followed_by_nominal: bool = False,
    ) -> List[Dict[str, Any]]:
        norm_sf = normalize_bodo(surface)
        recs = self.by_surface.get(norm_sf, [])
        if not recs and canonical_override:
            recs = self.by_canonical.get(normalize_bodo(canonical_override), [])
        if not recs:
            return []

        pos_set = _norm_pos_set(stem_pos)
        if pos_set:
            pos_recs = [r for r in recs if _pos_compatible(r.get("applies_to", ["any"]), pos_set)]
            if pos_recs:
                recs = pos_recs

        if len(recs) > 1:
            if followed_by_nominal:
                nom_recs = [r for r in recs if r.get("affix_type") in ("nominal_suffix", "derivational_suffix")]
                if nom_recs:
                    recs = nom_recs
            elif pos_set and pos_set.issubset({"noun", "pronoun"}):
                nom_recs = [r for r in recs if r.get("affix_type") == "nominal_suffix"]
                if nom_recs:
                    recs = nom_recs
            elif pos_set == {"verb"}:
                verb_recs = [r for r in recs if r.get("affix_type") == "verbal_suffix"]
                if verb_recs:
                    recs = verb_recs
        return recs

    def summarize_surface(
        self,
        surface: str,
        canonical_override: Optional[str] = None,
        stem_pos: Optional[Union[str, Iterable[str]]] = None,
        followed_by_nominal: bool = False,
    ) -> Dict[str, Any]:
        norm_sf = normalize_bodo(surface)
        recs = self._select_records(
            surface,
            canonical_override=canonical_override,
            stem_pos=stem_pos,
            followed_by_nominal=followed_by_nominal,
        )

        if not recs:
            return {
                "suffix": canonical_override or norm_sf,
                "surface": norm_sf,
                "slot_layer": "inner_verbal",
                "applies_to": ["any"],
                "result_pos": "same",
                "ipa": bodo_word_to_ipa(norm_sf, use_suffixes=False) if norm_sf and norm_sf[0] not in MATRAS else "",
                "r": [], "e": [], "b": [], "ids": [],
            }

        primary = recs[0]
        ipa = primary.get("ipa", "")
        for k, v in primary.get("variant_ipa", {}).items():
            if normalize_bodo(k) == norm_sf:
                ipa = v
                break

        en_list, bo_list, ids, applies_merged = [], [], [], []
        for r in recs:
            if r.get("id"):
                ids.append(str(r["id"]))
            for m in r.get("e", []):
                if m and m not in en_list:
                    en_list.append(m)
            for m in r.get("b", []):
                if m and m not in bo_list:
                    bo_list.append(m)
            for ap in r.get("applies_to", []):
                if ap not in applies_merged:
                    applies_merged.append(ap)

        return {
            "suffix": primary.get("suffix", canonical_override or norm_sf),
            "surface": norm_sf,
            "slot_layer": primary.get("slot_layer", "inner_verbal"),
            "applies_to": applies_merged or ["any"],
            "result_pos": primary.get("result_pos", "same"),
            "ipa": ipa,
            "r": list(primary.get("r", [])),
            "e": en_list,
            "b": bo_list,
            "ids": ids,
        }


class PrefixInventory:
    """Loaded POS-aware Bodo prefix & numeral definitive inventory."""

    def __init__(self, records: Optional[List[Dict[str, Any]]] = None) -> None:
        self.records: List[Dict[str, Any]] = records if records is not None else list(_DEFAULT_PREFIX_FALLBACK)
        self.by_surface: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.by_canonical: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._sorted_surfaces: List[str] = []
        self._rebuild()

    def _rebuild(self) -> None:
        self.by_surface.clear()
        self.by_canonical.clear()
        self.by_category.clear()

        for rec in self.records:
            canon = normalize_bodo(str(rec.get("prefix", "")))
            if canon:
                self.by_canonical[canon].append(rec)
            cat = str(rec.get("category") or "general")
            self.by_category[cat].append(rec)

            surfaces = rec.get("surface_forms") or []
            if not surfaces and canon:
                surfaces = [canon] + [normalize_bodo(v) for v in rec.get("variants", [])]
            for sf in surfaces:
                norm_sf = normalize_bodo(str(sf))
                if norm_sf:
                    self.by_surface[norm_sf].append(rec)

        self._sorted_surfaces = sorted(self.by_surface.keys(), key=len, reverse=True)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "PrefixInventory":
        p = Path(path)
        with p.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("prefixes"), list):
            records = data["prefixes"]
        elif isinstance(data, list):
            records = data
        else:
            raise ValueError(f"Unsupported prefix JSON structure in {p}")
        return cls(records)

    def categories_for_surface(self, surface: str) -> Set[str]:
        norm_sf = normalize_bodo(surface)
        return {str(r.get("category") or "general") for r in self.by_surface.get(norm_sf, [])}

    def harmony_matches(self, surface: str, stem: str, category: Optional[str] = None) -> bool:
        """Validate vowel harmony for harmonic prefixes (ग/गा/गि/गु/गे/गो, फ/फा/फि/फु/फे/फो)."""
        recs = self.by_surface.get(normalize_bodo(surface), [])
        if category:
            recs = [r for r in recs if r.get("category") == category] or recs
        harmonies = [r.get("vowel_harmony") for r in recs if r.get("vowel_harmony")]
        if not harmonies:
            return True
        if "ɯ" in harmonies:
            return True
        stem_v = _first_vowel_of_stem(stem)
        return (stem_v is None) or (stem_v in harmonies)

    def is_compatible_with_pos(self, surface: str, stem_pos: Set[str], category: Optional[str] = None) -> bool:
        if not stem_pos:
            return True
        recs = self.by_surface.get(normalize_bodo(surface), [])
        if category:
            recs = [r for r in recs if r.get("category") == category] or recs
        if not recs:
            return True
        return any(_pos_compatible(r.get("applies_to", ["any"]), stem_pos) for r in recs)

    def summarize_surface(
        self,
        surface: str,
        preferred_category: Optional[str] = None,
        stem_pos: Optional[Union[str, Iterable[str]]] = None,
    ) -> Dict[str, Any]:
        norm_sf = normalize_bodo(surface)
        all_recs = self.by_surface.get(norm_sf, [])
        recs = (
            [r for r in all_recs if r.get("category") == preferred_category] or all_recs
            if preferred_category
            else all_recs
        )
        pos_set = _norm_pos_set(stem_pos)
        if recs and pos_set:
            pos_recs = [r for r in recs if _pos_compatible(r.get("applies_to", ["any"]), pos_set)]
            if pos_recs:
                recs = pos_recs

        if not recs:
            return {
                "prefix": norm_sf, "surface": norm_sf,
                "category": preferred_category or "general",
                "applies_to": ["any"],
                "ipa": bodo_word_to_ipa(norm_sf, use_suffixes=False),
                "r": [], "e": [], "b": [], "ids": [],
            }

        primary = recs[0]
        ipa = primary.get("ipa", "")
        for k, v in primary.get("variant_ipa", {}).items():
            if normalize_bodo(k) == norm_sf:
                ipa = v
                break

        en_list, bo_list, ids = [], [], []
        for r in recs:
            if r.get("id"):
                ids.append(str(r["id"]))
            for m in r.get("e", []):
                if m and m not in en_list:
                    en_list.append(m)
            for m in r.get("b", []):
                if m and m not in bo_list:
                    bo_list.append(m)

        return {
            "prefix": primary.get("prefix", norm_sf),
            "surface": norm_sf,
            "category": primary.get("category", preferred_category or "general"),
            "applies_to": list(primary.get("applies_to", ["any"])),
            "ipa": ipa,
            "r": list(primary.get("r", [])),
            "e": en_list,
            "b": bo_list,
            "ids": ids,
        }


_DEFAULT_SUFFIX_INVENTORY: Optional[SuffixInventory] = None
_DEFAULT_PREFIX_INVENTORY: Optional[PrefixInventory] = None

def load_prefixes(path: Optional[Union[str, Path]] = None) -> PrefixInventory:
    """Load prefixes.json from an explicit path or data/morphology."""
    if path is not None:
        return PrefixInventory.from_json(path)
    found = _find_json_file(("prefixes.json",))
    return PrefixInventory.from_json(found) if found is not None else PrefixInventory()


def load_suffixes(path: Optional[Union[str, Path]] = None) -> SuffixInventory:
    """Load suffixes.json from an explicit path or data/morphology."""
    if path is not None:
        return SuffixInventory.from_json(path)
    found = _find_json_file(("suffixes.json",))
    return SuffixInventory.from_json(found) if found is not None else SuffixInventory()


def get_default_suffix_inventory() -> SuffixInventory:
    global _DEFAULT_SUFFIX_INVENTORY
    if _DEFAULT_SUFFIX_INVENTORY is None:
        _DEFAULT_SUFFIX_INVENTORY = load_suffixes()
    return _DEFAULT_SUFFIX_INVENTORY


def get_default_prefix_inventory() -> PrefixInventory:
    global _DEFAULT_PREFIX_INVENTORY
    if _DEFAULT_PREFIX_INVENTORY is None:
        _DEFAULT_PREFIX_INVENTORY = load_prefixes()
    return _DEFAULT_PREFIX_INVENTORY


# ==============================================================================
# Forward Pipeline: Devanagari -> IPA & Standardized Roman
# ==============================================================================
def normalize_bodo(text: str) -> str:
    """NFC-normalize, unify Bodo apostrophes to U+02BC, and collapse duplicate anusvara (ंं -> ं)."""
    text = unicodedata.normalize("NFC", text.strip())
    for ap in APOSTROPHES:
        text = text.replace(ap, "\u02bc")
    text = re.sub(r"\u0902{2,}", "\u0902", text)
    return text


def is_indeclinable(word: str, word_pos: Optional[Union[str, Iterable[str]]] = None) -> bool:
    """Return True if word is a shielded Bodo महरथि (indeclinable particle)."""
    w = normalize_bodo(word)
    if w in INDECLINABLE_SHIELD:
        return True
    pos_set = _norm_pos_set(word_pos)
    return bool(pos_set and pos_set.issubset(INDECLINABLE_POS))


def tokenize(word: str) -> List[Token]:
    tokens: List[Token] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if ch in CONSONANTS_IPA:
            base = ch
            if i + 1 < n and word[i + 1] == NUKTA and (ch + NUKTA) in CONSONANTS_IPA:
                base = ch + NUKTA
                i += 1
            tok = Token(kind="C", char=base, ipa=CONSONANTS_IPA[base], roman=CONSONANTS_ROMAN[base])
            i += 1
            while i < n:
                nxt = word[i]
                if nxt in MATRAS:
                    tok.vowel = MATRAS[nxt]
                elif nxt == HALANT:
                    tok.halant = True
                elif nxt == "\u02bc":
                    tok.forced_inherent = True
                elif nxt in (ANUSVARA, CANDRABINDU, VISARGA):
                    tok.nasal = nxt
                else:
                    break
                i += 1
            tokens.append(tok)
        elif ch in INDEPENDENT_VOWELS:
            v_phon = INDEPENDENT_VOWELS[ch]
            tok = Token(kind="V", char=ch, ipa=v_phon, roman=v_phon, vowel=v_phon)
            i += 1
            while i < n:
                nxt = word[i]
                if nxt == "\u02bc":
                    i += 1
                elif nxt in (ANUSVARA, CANDRABINDU, VISARGA):
                    tok.nasal = nxt
                    i += 1
                else:
                    break
            tokens.append(tok)
        else:
            tokens.append(Token(kind="OTHER", char=ch, ipa=ch, roman=ch))
            i += 1
    return tokens


def _is_clean_halant_prev(tokens: List[Token], idx: int) -> bool:
    return (
        idx > 0
        and tokens[idx - 1].kind == "C"
        and tokens[idx - 1].halant
        and tokens[idx - 1].vowel is None
        and tokens[idx - 1].nasal is None
    )


def _has_earlier_vowel_in_segment(tokens: List[Token], idx: int) -> bool:
    j = idx - 1
    while j >= 0 and tokens[j].kind != "OTHER":
        if tokens[j].kind == "V" or (tokens[j].kind == "C" and bool(tokens[j].vowel)):
            return True
        j -= 1
    return False


def _retains_cluster_final_schwa(tokens: List[Token], idx: int) -> bool:
    t = tokens[idx]
    if not _is_clean_halant_prev(tokens, idx):
        return False
    if t.char == tokens[idx - 1].char:
        return False
    if t.char in ("र", "ल"):
        return True
    return not _has_earlier_vowel_in_segment(tokens, idx)


def _will_have_vowel(tokens: List[Token], idx: int) -> bool:
    if idx >= len(tokens) or tokens[idx].kind == "OTHER":
        return False
    t = tokens[idx]
    if t.kind == "V" or t.vowel is not None or t.forced_inherent or t.nasal is not None:
        return True
    if t.halant:
        return _will_have_vowel(tokens, idx + 1)
    is_final = (idx + 1 >= len(tokens)) or (tokens[idx + 1].kind == "OTHER")
    return _retains_cluster_final_schwa(tokens, idx) if is_final else True


def _resolve_simple_tokens(word: str) -> List[Token]:
    tokens = tokenize(word)
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok.kind != "C" or tok.vowel is not None or tok.halant:
            continue
        is_initial = (i == 0) or (tokens[i - 1].kind == "OTHER")
        is_final = (i == n - 1) or (tokens[i + 1].kind == "OTHER")

        if tok.forced_inherent or tok.nasal is not None:
            tok.vowel = "ɔ"
        elif is_initial and is_final:
            tok.vowel = "ɔ"
        elif is_final:
            tok.vowel = "ɔ" if _retains_cluster_final_schwa(tokens, i) else ""
        elif is_initial:
            tok.vowel = "ɔ"
        else:
            nxt = tokens[i + 1] if i + 1 < n else None
            if nxt and nxt.kind == "V" and nxt.char == "इ":
                tok.vowel = "ɔ"
                continue
            if nxt and nxt.kind == "C" and nxt.halant:
                after_conj = tokens[i + 2] if i + 2 < n else None
                if not (after_conj and after_conj.kind == "C" and after_conj.char in ("र", "ल")):
                    tok.vowel = "ɔ"
                    continue
            if (
                nxt and nxt.kind == "C" and not nxt.halant
                and nxt.vowel is None and not nxt.forced_inherent and nxt.nasal is None
                and i + 2 < n and tokens[i + 2].kind == "C"
                and (tokens[i + 2].vowel is not None or tokens[i + 2].nasal is not None)
            ):
                tok.vowel = "ɔ"
                continue
            prev = tokens[i - 1]
            prev_ended_in_vowel = (
                (prev.kind == "V" and prev.nasal is None)
                or (prev.kind == "C" and bool(prev.vowel) and prev.nasal is None)
            )
            tok.vowel = "" if (prev_ended_in_vowel and _will_have_vowel(tokens, i + 1)) else "ɔ"
    return tokens


def _stem_has_illegal_final_cluster(stem: str) -> bool:
    toks = _resolve_simple_tokens(stem)
    if len(toks) >= 2 and toks[-1].kind == "C" and toks[-1].vowel == "":
        prev = toks[-2]
        if prev.kind == "C" and (prev.halant or prev.nasal is not None):
            return True
    return False


def _match_known_root(stem: str, roots: Union[Set[str], Dict[str, Any]]) -> Optional[str]:
    if not stem or not roots:
        return None
    if stem in roots:
        return stem
    if stem[-1] in CONSONANTS_IPA:
        with_ap = stem + "\u02bc"
        if with_ap in roots:
            return with_ap
    return None


def segment_for_g2p(
    word: str,
    suffix_inventory: Optional[SuffixInventory] = None,
    known_stems: Optional[Union[Set[str], Dict[str, Any]]] = None,
    prefix_inventory: Optional[PrefixInventory] = None,
    word_pos: Optional[Union[str, Iterable[str]]] = None,
) -> List[str]:
    """Split a word into morphemes using INDECLINABLE_SHIELD + monotonic 4-layer peeling."""
    w = normalize_bodo(word)
    if not w or is_indeclinable(w, word_pos=word_pos):
        return [w] if w else []

    inv = suffix_inventory or get_default_suffix_inventory()
    pinv = prefix_inventory or get_default_prefix_inventory()
    norm_stems = _normalize_roots(known_stems) if known_stems else None

    def _match_g2p_prefix(target: str) -> Optional[Tuple[str, str]]:
        for pref in pinv._sorted_surfaces:
            if len(target) <= len(pref) or not target.startswith(pref):
                continue
            rem = target[len(pref):]
            if not rem or rem[0] in MATRAS or rem[0] in (HALANT, ANUSVARA, CANDRABINDU, VISARGA, "\u02bc"):
                continue
            cats = pinv.categories_for_surface(pref) & _G2P_SCHWA_SAFE_PREFIX_CATEGORIES
            if not cats:
                continue
            if "numeral_definitive" in cats and (rem in BODO_CARDINAL_NUMERALS or is_bodo_numeral(rem)):
                return pref, rem
            non_num_cats = cats - {"numeral_definitive"}
            if non_num_cats and norm_stems and len(rem) >= 2 and rem in norm_stems:
                return pref, rem
        return None

    if not (norm_stems and w in norm_stems):
        early_pref = _match_g2p_prefix(w)
        if early_pref is not None:
            return [early_pref[0], early_pref[1]]

    # 4-Rank monotonic right-to-left peeling:
    # 0 (enclitic) -> 1 (outer_inflectional) -> 2 (derivational) -> 3 (inner_verbal)
    peeled_suf: List[str] = []
    cur = w
    cur_rank = 0
    while True:
        matched = None
        next_rank = cur_rank
        for suf in inv._sorted_g2p_suffixes:
            if len(cur) <= len(suf) or not cur.endswith(suf):
                continue
            ranks = inv.ranks_for_surface(suf)
            valid_ranks = [r for r in ranks if r >= cur_rank]
            if not valid_ranks:
                continue
            stem = cur[: -len(suf)]
            if len(stem) < 2 or stem.endswith(HALANT) or _stem_has_illegal_final_cluster(stem):
                continue
            matched = suf
            next_rank = min(valid_ranks)
            cur = stem
            peeled_suf.append(suf)
            break
        if not matched:
            break
        cur_rank = next_rank

    peeled_suf.reverse()

    peeled_pref: Optional[str] = None
    stem_for_pref = cur
    if not (norm_stems and (w in norm_stems or cur in norm_stems)):
        pref_hit = _match_g2p_prefix(cur)
        if pref_hit is not None:
            peeled_pref, stem_for_pref = pref_hit

    has_phon_trigger = any(
        s in inv.cvc_schwa_suffixes or s in inv.special_cluster_suffixes
        for s in peeled_suf
    )
    stem_verified = bool(
        (norm_stems and _match_known_root(stem_for_pref, norm_stems))
        or (peeled_pref is not None)
    )

    if peeled_pref is not None or (peeled_suf and (has_phon_trigger or stem_verified)):
        parts: List[str] = []
        if peeled_pref is not None:
            parts.append(peeled_pref)
        parts.append(stem_for_pref)
        parts.extend(peeled_suf)
        return parts

    return [w]


def _resolve_tokens(
    word: str,
    use_suffixes: bool = True,
    suffix_inventory: Optional[SuffixInventory] = None,
    known_stems: Optional[Union[Set[str], Dict[str, Any]]] = None,
    prefix_inventory: Optional[PrefixInventory] = None,
    word_pos: Optional[Union[str, Iterable[str]]] = None,
) -> List[Token]:
    if not use_suffixes:
        return _resolve_simple_tokens(word)
    inv = suffix_inventory or get_default_suffix_inventory()
    parts = segment_for_g2p(
        word,
        suffix_inventory=inv,
        known_stems=known_stems,
        prefix_inventory=prefix_inventory,
        word_pos=word_pos,
    )
    if len(parts) == 1:
        return _resolve_simple_tokens(parts[0])
    tokens: List[Token] = []
    for idx, part in enumerate(parts):
        part_norm = inv.special_cluster_suffixes.get(part, part) if idx > 0 else part
        tokens.extend(_resolve_simple_tokens(part_norm))
    return tokens


def _prev_vowel_phoneme(tokens: List[Token], idx: int) -> Optional[str]:
    if idx == 0:
        return None
    prev = tokens[idx - 1]
    if prev.nasal is not None:
        return None
    if prev.kind == "V":
        return prev.vowel
    if prev.kind == "C" and prev.vowel:
        return prev.vowel
    return None


def _is_coda_glide(tokens: List[Token], idx: int) -> bool:
    if idx >= len(tokens):
        return False
    t = tokens[idx]
    return t.kind == "C" and t.char in ("य", "व") and not t.halant and t.vowel == "" and t.nasal is None


def _lookup_lexicon(
    word: str, field: str, lexicon: Optional[LexiconMap], profile: Optional[str] = None
) -> Optional[str]:
    active_lex: LexiconMap = {**DEFAULT_LEXICON, **(lexicon or {})}
    entry = active_lex.get(word)
    if entry is None:
        return None
    if isinstance(entry, str):
        return entry if field == "ipa" else None
    if isinstance(entry, dict):
        if field == "roman" and profile:
            prof_val = entry.get(f"roman_{profile}")
            if prof_val:
                return prof_val
        return entry.get(field)
    return None


def tokens_to_ipa(tokens: List[Token], w_vowel: str = "ɯ", o_vowel: str = "ɔ") -> str:
    out: List[str] = []
    for i, tok in enumerate(tokens):
        if tok.kind == "OTHER":
            out.append(tok.ipa)
            continue
        if tok.kind == "V":
            seg = tok.ipa
            if tok.nasal == ANUSVARA:
                seg += "ŋ"
            elif tok.nasal == CANDRABINDU:
                seg += "\u0303"
            elif tok.nasal == VISARGA:
                seg += "h"
            out.append(seg)
            continue
        prev_v = _prev_vowel_phoneme(tokens, i)
        if not tok.halant and tok.vowel == "" and prev_v is not None:
            if tok.char == "य" and not prev_v.endswith("i"):
                out.append("i")
                continue
            if tok.char == "व":
                out.append("o" if prev_v == "e" else "u")
                continue
        seg = tok.ipa + (tok.vowel or "")
        if tok.nasal == ANUSVARA:
            seg += "ŋ"
        elif tok.nasal == CANDRABINDU:
            seg += "\u0303"
        elif tok.nasal == VISARGA:
            seg += "h"
        out.append(seg)
    return "".join(out).replace("ɯ", w_vowel).replace("ɔ", o_vowel)


def _map_roman_vowel(phoneme: str, profile: str, before_coda_glide: bool, au_style: str) -> str:
    if phoneme == "a":
        return "aa" if (profile == "phonetic" and not before_coda_glide) else "a"
    if phoneme == "ɔ":
        return "o"
    if phoneme == "ɯ":
        return "w"
    if phoneme == "ɯi":
        return "wi"
    if phoneme == "ɯu":
        return au_style
    return phoneme


def tokens_to_roman(
    tokens: List[Token], profile: str = "standard", j_as_z: bool = False, au_style: str = "wu"
) -> str:
    out: List[str] = []
    for i, tok in enumerate(tokens):
        if tok.kind == "OTHER":
            out.append(tok.roman)
            continue
        next_is_glide = (tok.nasal is None) and _is_coda_glide(tokens, i + 1)
        if tok.kind == "V":
            seg = _map_roman_vowel(tok.vowel or "", profile, next_is_glide, au_style)
            if tok.nasal == ANUSVARA:
                seg += "ng"
            elif tok.nasal == VISARGA:
                seg += "h"
            out.append(seg)
            continue
        prev_v = _prev_vowel_phoneme(tokens, i)
        if not tok.halant and tok.vowel == "" and prev_v is not None:
            if tok.char == "य" and not prev_v.endswith("i"):
                out.append("i")
                continue
            if tok.char == "व":
                out.append("o" if prev_v == "e" else "u")
                continue
        cons = "z" if (j_as_z and tok.char == "ज") else tok.roman
        vow = _map_roman_vowel(tok.vowel, profile, next_is_glide, au_style) if tok.vowel else ""
        seg = cons + vow
        if tok.nasal == ANUSVARA:
            seg += "ng"
        elif tok.nasal == VISARGA:
            seg += "h"
        out.append(seg)
    return "".join(out)


def bodo_word_to_ipa(
    word: str,
    lexicon: Optional[LexiconMap] = None,
    w_vowel: str = "ɯ",
    o_vowel: str = "ɔ",
    use_suffixes: bool = True,
    suffix_inventory: Optional[SuffixInventory] = None,
    known_stems: Optional[Union[Set[str], Dict[str, Any]]] = None,
    prefix_inventory: Optional[PrefixInventory] = None,
    word_pos: Optional[Union[str, Iterable[str]]] = None,
) -> str:
    word = normalize_bodo(word)
    if not word:
        return ""
    override = _lookup_lexicon(word, "ipa", lexicon)
    if override is not None:
        return override.replace("ɯ", w_vowel).replace("ɔ", o_vowel)
    tokens = _resolve_tokens(
        word,
        use_suffixes=use_suffixes,
        suffix_inventory=suffix_inventory,
        known_stems=known_stems,
        prefix_inventory=prefix_inventory,
        word_pos=word_pos,
    )
    return tokens_to_ipa(tokens, w_vowel=w_vowel, o_vowel=o_vowel)


def bodo_word_to_roman(
    word: str,
    lexicon: Optional[LexiconMap] = None,
    profile: str = "standard",
    j_as_z: bool = False,
    au_style: str = "wu",
    use_suffixes: bool = True,
    suffix_inventory: Optional[SuffixInventory] = None,
    known_stems: Optional[Union[Set[str], Dict[str, Any]]] = None,
    prefix_inventory: Optional[PrefixInventory] = None,
    word_pos: Optional[Union[str, Iterable[str]]] = None,
) -> str:
    word = normalize_bodo(word)
    if not word:
        return ""
    override = _lookup_lexicon(word, "roman", lexicon, profile=profile)
    if override is not None:
        return override
    tokens = _resolve_tokens(
        word,
        use_suffixes=use_suffixes,
        suffix_inventory=suffix_inventory,
        known_stems=known_stems,
        prefix_inventory=prefix_inventory,
        word_pos=word_pos,
    )
    return tokens_to_roman(tokens, profile=profile, j_as_z=j_as_z, au_style=au_style)


def bodo_text_to_ipa(text: str, **kwargs) -> str:
    return " ".join(bodo_word_to_ipa(w, **kwargs) for w in text.split())


def bodo_text_to_roman(text: str, **kwargs) -> str:
    return " ".join(bodo_word_to_roman(w, **kwargs) for w in text.split())


def bodo_text_to_roman_variants(
    text: str,
    lexicon: Optional[LexiconMap] = None,
    profiles: Tuple[str, ...] = ("standard", "phonetic"),
    include_z_variant: bool = False,
    au_style: str = "wu",
    use_suffixes: bool = True,
    suffix_inventory: Optional[SuffixInventory] = None,
    known_stems: Optional[Union[Set[str], Dict[str, Any]]] = None,
    prefix_inventory: Optional[PrefixInventory] = None,
    word_pos: Optional[Union[str, Iterable[str]]] = None,
) -> List[str]:
    variants: List[str] = []
    seen: Set[str] = set()

    def add(val: str) -> None:
        key = val.lower()
        if val and key not in seen:
            seen.add(key)
            variants.append(val)

    for prof in profiles:
        add(bodo_text_to_roman(
            text, lexicon=lexicon, profile=prof, j_as_z=False, au_style=au_style,
            use_suffixes=use_suffixes, suffix_inventory=suffix_inventory,
            known_stems=known_stems, prefix_inventory=prefix_inventory, word_pos=word_pos,
        ))
        if include_z_variant:
            add(bodo_text_to_roman(
                text, lexicon=lexicon, profile=prof, j_as_z=True, au_style=au_style,
                use_suffixes=use_suffixes, suffix_inventory=suffix_inventory,
                known_stems=known_stems, prefix_inventory=prefix_inventory, word_pos=word_pos,
            ))
    return variants


def bodo_text_to_g2p(
    text: str,
    lexicon: Optional[LexiconMap] = None,
    w_vowel: str = "ɯ",
    o_vowel: str = "ɔ",
    roman_profiles: Tuple[str, ...] = ("standard",),
    include_z_variant: bool = False,
    au_style: str = "wu",
    use_suffixes: bool = True,
    suffix_inventory: Optional[SuffixInventory] = None,
    known_stems: Optional[Union[Set[str], Dict[str, Any]]] = None,
    prefix_inventory: Optional[PrefixInventory] = None,
    word_pos: Optional[Union[str, Iterable[str]]] = None,
) -> Dict[str, Union[str, List[str]]]:
    ipa = bodo_text_to_ipa(
        text, lexicon=lexicon, w_vowel=w_vowel, o_vowel=o_vowel,
        use_suffixes=use_suffixes, suffix_inventory=suffix_inventory,
        known_stems=known_stems, prefix_inventory=prefix_inventory, word_pos=word_pos,
    )
    roman_list = bodo_text_to_roman_variants(
        text, lexicon=lexicon, profiles=roman_profiles, include_z_variant=include_z_variant,
        au_style=au_style, use_suffixes=use_suffixes, suffix_inventory=suffix_inventory,
        known_stems=known_stems, prefix_inventory=prefix_inventory, word_pos=word_pos,
    )
    return {"ipa": ipa, "r": roman_list}


# ==============================================================================
# Morphological Prefix + Suffix Decomposition (POS-Aware & Slot-Ordered)
# ==============================================================================
def _ends_in_vowel_sound(stem: str) -> bool:
    if not stem:
        return False
    last = stem[-1]
    return (last in MATRAS) or (last in INDEPENDENT_VOWELS) or (last == "\u02bc")


def _normalize_roots(
    known_roots: Optional[Union[Set[str], Dict[str, Any]]],
) -> Union[Set[str], Dict[str, Any]]:
    if not known_roots:
        return set()
    if isinstance(known_roots, dict):
        if any("'" in k for k in known_roots):
            return {normalize_bodo(k) for k in known_roots}
        return known_roots
    return {normalize_bodo(k) for k in known_roots}


def _normalize_pos_map(
    known_pos: Optional[Dict[str, Union[str, Iterable[str]]]],
) -> Dict[str, Set[str]]:
    if not known_pos:
        return {}
    return {normalize_bodo(k): _norm_pos_set(v) for k, v in known_pos.items()}


def decompose_bodo_word(
    word: str,
    known_roots: Optional[Union[Set[str], Dict[str, Any]]] = None,
    suffix_inventory: Optional[SuffixInventory] = None,
    prefix_inventory: Optional[PrefixInventory] = None,
    include_prefixes: bool = True,
    max_depth: int = 4,
    max_results: int = 5,
    known_pos: Optional[Dict[str, Union[str, Iterable[str]]]] = None,
    word_pos: Optional[Union[str, Iterable[str]]] = None,
) -> List[Dict[str, Any]]:
    """Decompose an affixed Bodo word into [prefixes] + stem + [suffixes] with POS propagation & slot constraints."""
    norm_w = normalize_bodo(word)
    if not norm_w or " " in norm_w or is_indeclinable(norm_w, word_pos=word_pos):
        return []

    inv = suffix_inventory or get_default_suffix_inventory()
    pinv = prefix_inventory or get_default_prefix_inventory()
    roots = _normalize_roots(known_roots)
    pos_map = _normalize_pos_map(known_pos)

    # Tuple: (pref_chain, stem, rev_suf_chain, stem_found, is_num_def, pos_ok)
    found_paths: List[
        Tuple[List[Tuple[str, Optional[str]]], str, List[Tuple[str, Optional[str]]], bool, bool, bool]
    ] = []
    seen_sigs: Set[Tuple[Tuple[str, ...], str, Tuple[str, ...]]] = set()

    def _prefix_result_pos(pf: str, pcat: Optional[str]) -> Any:
        p_recs = pinv.by_surface.get(normalize_bodo(pf), [])
        if pcat:
            p_recs = [r for r in p_recs if r.get("category") == pcat] or p_recs
        return p_recs[0].get("result_pos") if p_recs else "same"

    def _next_is_nominal(suf_list: List[Tuple[str, Optional[str]]], idx: int) -> bool:
        if idx + 1 >= len(suf_list):
            return False
        nsf, nck = suf_list[idx + 1]
        nrecs = inv.by_surface.get(normalize_bodo(nsf), [])
        if not nrecs and nck:
            nrecs = inv.by_canonical.get(normalize_bodo(nck), [])
        return any(r.get("affix_type") == "nominal_suffix" for r in nrecs)

    def _check_path_pos(
        pref_chain: List[Tuple[str, Optional[str]]],
        stem: str,
        rev_suf: List[Tuple[str, Optional[str]]],
    ) -> bool:
        cur_pos = set(pos_map.get(stem, set()))
        if not cur_pos:
            return True

        for pf, pcat in reversed(pref_chain):
            if not pinv.is_compatible_with_pos(pf, cur_pos, category=pcat):
                return False
            cur_pos = _advance_pos(cur_pos, _prefix_result_pos(pf, pcat))

        for idx, (sf, ck) in enumerate(rev_suf):
            if not inv.is_compatible_with_pos(sf, cur_pos, canonical_override=ck):
                return False
            s_obj = inv.summarize_surface(
                sf,
                canonical_override=ck,
                stem_pos=cur_pos,
                followed_by_nominal=_next_is_nominal(rev_suf, idx),
            )
            cur_pos = _advance_pos(cur_pos, s_obj.get("result_pos"))

        return True

    def _record(
        pref_chain: List[Tuple[str, Optional[str]]],
        stem: str,
        suf_chain: List[Tuple[str, Optional[str]]],
        stem_found: bool,
        is_num_def: bool = False,
    ) -> None:
        rev_suf = list(reversed(suf_chain))
        sig = (tuple(p for p, _ in pref_chain), stem, tuple(s for s, _ in rev_suf))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            pos_ok = _check_path_pos(pref_chain, stem, rev_suf)
            found_paths.append((list(pref_chain), stem, rev_suf, stem_found, is_num_def, pos_ok))

    def _try_prefixes_on(cur: str, suf_chain: List[Tuple[str, Optional[str]]]) -> None:
        if not include_prefixes or not pinv._sorted_surfaces:
            return
        for pref in pinv._sorted_surfaces:
            if len(cur) <= len(pref) or not cur.startswith(pref):
                continue
            rem = cur[len(pref):]
            if not rem or rem[0] in MATRAS or rem[0] in (HALANT, ANUSVARA, CANDRABINDU, VISARGA, "\u02bc"):
                continue

            cats = pinv.categories_for_surface(pref)
            if "numeral_definitive" in cats:
                num_match = None
                if rem in BODO_CARDINAL_NUMERALS or is_bodo_numeral(rem):
                    num_match = rem
                elif rem[-1] in CONSONANTS_IPA and ((rem + "\u02bc") in BODO_CARDINAL_NUMERALS or is_bodo_numeral(rem + "\u02bc")):
                    num_match = rem + "\u02bc"
                if num_match is not None:
                    _record([(pref, "numeral_definitive")], num_match, suf_chain, True, is_num_def=True)
                    continue

            matched_root = _match_known_root(rem, roots)
            if matched_root is not None:
                non_num_cats = [c for c in cats if c != "numeral_definitive"]
                pref_cat = non_num_cats[0] if non_num_cats else next(iter(cats), None)
                if pref_cat == "numeral_definitive" and matched_root not in BODO_CARDINAL_NUMERALS:
                    continue
                if not pinv.harmony_matches(pref, matched_root, category=pref_cat):
                    continue
                _record([(pref, pref_cat)], matched_root, suf_chain, True, is_num_def=False)

    def _dfs(cur: str, suf_chain: List[Tuple[str, Optional[str]]], depth: int, min_rank: int) -> None:
        if len(found_paths) >= max_results * 6:
            return
        if depth > 0:
            matched_root = _match_known_root(cur, roots)
            if matched_root is None and is_bodo_numeral(cur):
                matched_root = cur
            if matched_root is not None:
                _record([], matched_root, suf_chain, True)

        _try_prefixes_on(cur, suf_chain)
        if depth >= max_depth or len(cur) <= 1:
            return

        for sf in inv._sorted_decomp_surfaces:
            if len(cur) <= len(sf) or not cur.endswith(sf):
                continue
            valid_ranks = [r for r in inv.ranks_for_surface(sf) if r >= min_rank]
            if not valid_ranks:
                continue
            stem = cur[: -len(sf)]
            if not stem or stem.endswith(HALANT):
                continue
            if (
                len(stem) == 1
                and _match_known_root(stem, roots) is None
                and stem not in INDEPENDENT_VOWELS
                and stem not in BODO_CARDINAL_NUMERALS
            ):
                continue
            _dfs(stem, suf_chain + [(sf, None)], depth + 1, min(valid_ranks))

        for ending, canon_key, req_vowel, allow_ng_sandhi in _MATRA_SUFFIX_RULES:
            if len(cur) <= len(ending) or not cur.endswith(ending):
                continue
            valid_ranks = [r for r in inv.ranks_for_surface(ending, canonical_override=canon_key) if r >= min_rank]
            if not valid_ranks:
                continue
            next_rank = min(valid_ranks)
            stem = cur[: -len(ending)]
            if not stem or stem.endswith(HALANT):
                continue

            if req_vowel:
                if _ends_in_vowel_sound(stem) or (
                    stem[-1] in CONSONANTS_IPA and _match_known_root(stem, roots) is not None
                ):
                    _dfs(stem, suf_chain + [(ending, canon_key)], depth + 1, next_rank)
            else:
                if ending == "ियारि":
                    candidate_stem = stem + "ि"
                    if _match_known_root(candidate_stem, roots) is not None or len(candidate_stem) >= 3:
                        _dfs(candidate_stem, suf_chain + [(ending, canon_key)], depth + 1, next_rank)
                    continue
                if stem[-1] in CONSONANTS_IPA:
                    _dfs(stem, suf_chain + [(ending, canon_key)], depth + 1, next_rank)
                    if allow_ng_sandhi and stem.endswith("ङ") and len(stem) >= 2:
                        _dfs(stem[:-1] + ANUSVARA, suf_chain + [(ending, canon_key)], depth + 1, next_rank)
                if ending == "ाय" and stem[-1] in CONSONANTS_IPA:
                    i_stem = stem + "ि"
                    if _match_known_root(i_stem, roots) is not None:
                        _dfs(i_stem, suf_chain + [(ending, canon_key)], depth + 1, next_rank)

        if cur.endswith("ि") and len(cur) >= 3 and min_rank <= 2:
            masc_stem = cur[:-1] + "ा"
            if _match_known_root(masc_stem, roots) is not None:
                _dfs(masc_stem, suf_chain + [("ि", "इ")], depth + 1, 2)

    _dfs(norm_w, [], 0, 0)

    if not found_paths:
        cur = norm_w
        cur_rank = 0
        fallback_suf: List[Tuple[str, Optional[str]]] = []
        for _ in range(max_depth):
            hit = None
            for sf in inv._sorted_decomp_surfaces:
                if len(cur) > len(sf) and len(sf) >= 2 and cur.endswith(sf):
                    valid_ranks = [r for r in inv.ranks_for_surface(sf) if r >= cur_rank]
                    if not valid_ranks:
                        continue
                    stem = cur[: -len(sf)]
                    if len(stem) >= 2 and not stem.endswith(HALANT):
                        hit = (stem, sf, min(valid_ranks))
                        break
            if not hit:
                break
            cur, sf, cur_rank = hit
            fallback_suf.append((sf, None))

        fallback_pref: List[Tuple[str, Optional[str]]] = []
        if include_prefixes and not fallback_suf:
            for pref in pinv._sorted_surfaces:
                if len(cur) <= len(pref) + 1 or not cur.startswith(pref):
                    continue
                cats = pinv.categories_for_surface(pref)
                if not (cats & _FALLBACK_PREFIX_CATEGORIES):
                    continue
                rem = cur[len(pref):]
                if rem[0] not in MATRAS and rem[0] != HALANT:
                    pcat = next(iter(cats & _FALLBACK_PREFIX_CATEGORIES))
                    fallback_pref.append((pref, pcat))
                    cur = rem
                    break

        if fallback_suf or fallback_pref:
            _record(fallback_pref, cur, fallback_suf, _match_known_root(cur, roots) is not None)

    found_paths.sort(
        key=lambda item: (
            not item[3],                     # 1. stem_found first
            not item[5],                     # 2. POS-compatible paths first
            -len(item[1]),                   # 3. longer verified stem preferred
            len(item[0]) + len(item[2]),     # 4. fewer affixes preferred
            bool(item[0]) and not item[4],   # 5. prefer suffix-only over non-numeral prefix
        )
    )

    results: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[Tuple[str, ...], str, Tuple[str, ...]]] = set()
    for pref_chain, stem, suf_chain, stem_found, _, pos_ok in found_paths:
        stem_pos = pos_map.get(stem, set())
        cur_pos = set(stem_pos)

        pref_objs: List[Dict[str, Any]] = []
        for pf, pcat in pref_chain:
            p_obj = pinv.summarize_surface(pf, preferred_category=pcat, stem_pos=cur_pos)
            pref_objs.append(p_obj)
            cur_pos = _advance_pos(cur_pos, _prefix_result_pos(pf, pcat))

        suf_objs: List[Dict[str, Any]] = []
        for idx, (sf, ck) in enumerate(suf_chain):
            s_obj = inv.summarize_surface(
                sf,
                canonical_override=ck,
                stem_pos=cur_pos,
                followed_by_nominal=_next_is_nominal(suf_chain, idx),
            )
            suf_objs.append(s_obj)
            cur_pos = _advance_pos(cur_pos, s_obj.get("result_pos"))

        p_key = tuple(p["prefix"] for p in pref_objs)
        s_key = tuple(s["suffix"] for s in suf_objs)
        dedup_key = (p_key, stem, s_key)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        formula = " + ".join(list(p_key) + [stem] + list(s_key))
        results.append({
            "word": norm_w,
            "stem": stem,
            "stem_found": stem_found,
            "stem_pos": sorted(stem_pos),
            "derived_pos": sorted(cur_pos),
            "pos_compatible": pos_ok,
            "stem_ipa": bodo_word_to_ipa(stem, suffix_inventory=inv, prefix_inventory=pinv),
            "stem_r": bodo_text_to_roman_variants(stem, suffix_inventory=inv, prefix_inventory=pinv),
            "prefixes": pref_objs,
            "suffixes": suf_objs,
            "formula": formula,
        })
        if len(results) >= max_results:
            break
    return results


# ==============================================================================
# Reverse Pipeline: Bodo Roman Normalizer, Transliterator & Fuzzy Index
# ==============================================================================
_ROMAN_CONSONANT_DIGRAPHS: List[Tuple[str, str]] = [
    ("chh", "छ"), ("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("jh", "झ"),
    ("th", "थ"), ("dh", "ध"), ("ph", "फ"), ("bh", "भ"), ("sh", "श"), ("ny", "ञ"),
    ("k", "क"), ("g", "ग"), ("j", "ज"), ("z", "ज"), ("t", "त"), ("d", "द"),
    ("n", "न"), ("p", "प"), ("f", "फ"), ("b", "ब"), ("m", "म"), ("y", "य"),
    ("r", "र"), ("l", "ल"), ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"),
]

_ROMAN_VOWEL_UNITS: List[Tuple[str, str, str]] = [
    ("wi", "ऐ", "ै"), ("wu", "औ", "ौ"), ("ai", "आइ", "ाय"), ("au", "आव", "ाव"),
    ("oi", "अय", "य"), ("ui", "उय", "ुय"), ("iu", "इउ", "िउ"), ("eo", "एव", "ेव"),
    ("a", "आ", "ा"), ("i", "इ", "ि"), ("u", "उ", "ु"), ("e", "ए", "े"),
    ("w", "ओ", "ो"), ("o", "अ", ""),
]

_VOWEL_MAP = {k: (ind, mat) for k, ind, mat in _ROMAN_VOWEL_UNITS}
_PURE_VOWELS = set("aeiou")
_ALL_VOWEL_CHARS = set("aeiouw")
_CLUSTER_ONSETS = {"क", "ख", "ग", "ज", "त", "थ", "द", "प", "फ", "ब", "स"}


def normalize_bodo_roman(text: str) -> str:
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z\s'-]", "", text.strip().lower())).strip()
    if not s:
        return ""
    s = s.replace("f", "ph").replace("z", "j").replace("v", "w")
    s = re.sub(r"a{2,}", "a", s)
    s = re.sub(r"e{2,}", "i", s)
    s = re.sub(r"i{2,}", "i", s)
    s = re.sub(r"u{2,}", "u", s)
    s = re.sub(r"o{2,}", "u", s)
    s = re.sub(r"(?<![aeiouw])wo", "wu", s)
    return s.replace("ao", "au").replace("ew", "eo")


def roman_to_loose_key(text: str) -> str:
    s = normalize_bodo_roman(text).replace("'", "").replace("-", "")
    if not s:
        return ""
    s = s.replace("ng", "N").replace("chh", "s").replace("ch", "s").replace("sh", "s")
    s = s.replace("kh", "k").replace("gh", "g").replace("th", "t").replace("dh", "d")
    s = s.replace("ph", "p").replace("bh", "b").replace("jh", "j")
    s = re.sub(r"(?<=[bcdfghjklmnpqrstvwxyzN])w", "o", s)
    s = re.sub(r"w(?![aeiou])", "o", s).replace("y", "i")
    return re.sub(r"([a-zN])\1+", r"\1", s)


def _parse_roman_word(word: str) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if ch in ("'", "-"):
            tokens.append(("OTHER", ch))
            i += 1
            continue
        prev_kind = tokens[-1][0] if tokens else None
        if word.startswith("ng", i):
            tokens.append(("C", "ङ") if (i + 2 < n and word[i + 2] in _ALL_VOWEL_CHARS) else ("NG", "ं"))
            i += 2
            continue
        if ch == "w":
            next_is_pure_v = (i + 1 < n) and (word[i + 1] in _PURE_VOWELS)
            if prev_kind == "V" or (prev_kind is None and next_is_pure_v):
                tokens.append(("C", "व"))
                i += 1
                continue
        matched_v = next(
            (v_rom for v_rom, _, _ in _ROMAN_VOWEL_UNITS if word.startswith(v_rom, i) and not (v_rom == "w" and prev_kind == "V")),
            None,
        )
        if matched_v is not None:
            tokens.append(("V", matched_v))
            i += len(matched_v)
            continue
        matched_c = next(((c_rom, c_dev) for c_rom, c_dev in _ROMAN_CONSONANT_DIGRAPHS if word.startswith(c_rom, i)), None)
        if matched_c is not None:
            tokens.append(("C", matched_c[1]))
            i += len(matched_c[0])
            continue
        tokens.append(("OTHER", ch))
        i += 1
    return tokens


def bodo_roman_word_to_devanagari(word: str) -> str:
    norm = normalize_bodo_roman(word)
    if not norm:
        return ""
    if "-" in norm:
        return "-".join(bodo_roman_word_to_devanagari(p) for p in norm.split("-"))
    tokens = _parse_roman_word(norm)
    out: List[str] = []
    n = len(tokens)
    for i, (kind, val) in enumerate(tokens):
        prev_kind = tokens[i - 1][0] if i > 0 else None
        next_tok = tokens[i + 1] if i + 1 < n else (None, None)
        if kind == "OTHER":
            if val != "'":
                out.append(val)
        elif kind == "NG":
            out.append("ं")
        elif kind == "C":
            out.append(val)
            if next_tok[0] == "C":
                if (i == 0) or ((val in _CLUSTER_ONSETS) and (next_tok[1] in ("र", "ल"))):
                    out.append(HALANT)
        elif kind == "V":
            ind_dev, matra = _VOWEL_MAP[val]
            if prev_kind == "C":
                if val == "o":
                    is_final = (i == n - 1)
                    prev_prev_is_vowel = (i >= 2 and tokens[i - 2][0] == "V")
                    next_syllable_has_vowel = (
                        (i + 1 < n and tokens[i + 1][0] == "V")
                        or (i + 2 < n and tokens[i + 1][0] == "C" and tokens[i + 2][0] in ("V", "NG"))
                    )
                    if is_final or (prev_prev_is_vowel and next_syllable_has_vowel):
                        out.append("'")
                else:
                    out.append(matra)
            else:
                out.append(ind_dev)
    return "".join(out)


def bodo_roman_to_devanagari(text: str) -> str:
    return " ".join(bodo_roman_word_to_devanagari(w) for w in text.split())


def _levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la > lb:
        a, b, la, lb = b, a, lb, la
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        curr = [j] + [0] * la
        row_min = j
        bj = b[j - 1]
        for i in range(1, la + 1):
            val = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + (0 if a[i - 1] == bj else 1))
            curr[i] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[la]


class BihungSearchIndex:
    """In-memory multi-tier, space-insensitive, numeral-aware & POS/affix-aware search index."""

    def __init__(
        self,
        lexicon: Optional[LexiconMap] = None,
        suffix_path: Optional[Union[str, Path]] = None,
        suffix_inventory: Optional[SuffixInventory] = None,
        prefix_path: Optional[Union[str, Path]] = None,
        prefix_inventory: Optional[PrefixInventory] = None,
    ) -> None:
        self.lexicon = lexicon or {}
        self.suffix_inventory = suffix_inventory or (load_suffixes(suffix_path) if suffix_path else get_default_suffix_inventory())
        self.prefix_inventory = prefix_inventory or (load_prefixes(prefix_path) if prefix_path else get_default_prefix_inventory())

        self.entries: List[Dict[str, Any]] = []
        self.dev_exact: Dict[str, List[int]] = defaultdict(list)
        self.dev_pos: Dict[str, Set[str]] = defaultdict(set)
        self.dev_compact: Dict[str, List[int]] = defaultdict(list)
        self.roman_exact: Dict[str, List[int]] = defaultdict(list)
        self.roman_strict: Dict[str, List[int]] = defaultdict(list)
        self.roman_compact: Dict[str, List[int]] = defaultdict(list)
        self.roman_loose: Dict[str, List[int]] = defaultdict(list)
        self.loose_compact: Dict[str, List[int]] = defaultdict(list)
        self._strict_keys: List[str] = []
        self._compact_keys: List[str] = []
        self._loose_keys: List[str] = []
        self._loose_compact_keys: List[str] = []

    @staticmethod
    def _compact(text: str) -> str:
        return re.sub(r"[\s-]+", "", text)

    @staticmethod
    def _entry_word(entry: Dict[str, Any]) -> str:
        return normalize_bodo(str(entry.get("base_word") or entry.get("word") or entry.get("headword") or ""))

    def add_entry(self, entry: Dict[str, Any]) -> None:
        idx = len(self.entries)
        self.entries.append(entry)

        word = self._entry_word(entry)
        if word:
            self.dev_exact[word].append(idx)
            tags = _norm_pos_set(entry.get("pos"))
            gram = _norm_pos_set(entry.get("grammar"))
            if gram & {"cardinal number", "ordinal number"}:
                tags.add("numeral")
            if gram & {"verb transitive", "verb intransitive", "auxiliary verb", "root verb"}:
                tags.add("verb")
            for p in tags:
                self.dev_pos[word].add(p)
            dev_c = self._compact(word)
            if dev_c:
                self.dev_compact[dev_c].append(idx)

        raw_r = entry.get("r", [])
        candidates: Set[str] = set()
        if isinstance(raw_r, list):
            candidates.update(str(x).strip() for x in raw_r if str(x).strip())
        elif isinstance(raw_r, str) and raw_r.strip():
            candidates.add(raw_r.strip())

        if word:
            for gen_r in bodo_text_to_roman_variants(
                word, lexicon=self.lexicon, profiles=("standard", "phonetic"), include_z_variant=True,
                suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory,
                word_pos=self.dev_pos.get(word),
            ):
                candidates.add(gen_r)

        seen_strict, seen_compact, seen_loose, seen_loose_c = set(), set(), set(), set()
        for r in candidates:
            low = r.lower().strip()
            if low:
                self.roman_exact[low].append(idx)
            sk = normalize_bodo_roman(r)
            if sk:
                if sk not in seen_strict:
                    seen_strict.add(sk)
                    self.roman_strict[sk].append(idx)
                sk_c = self._compact(sk)
                if sk_c and sk_c not in seen_compact:
                    seen_compact.add(sk_c)
                    self.roman_compact[sk_c].append(idx)
            lk = roman_to_loose_key(r)
            if lk:
                if lk not in seen_loose:
                    seen_loose.add(lk)
                    self.roman_loose[lk].append(idx)
                lk_c = self._compact(lk)
                if lk_c and lk_c not in seen_loose_c:
                    seen_loose_c.add(lk_c)
                    self.loose_compact[lk_c].append(idx)

    @staticmethod
    def _is_affix_inventory_file(fp: Path) -> bool:
        low = fp.name.lower()
        return ("prefix" in low or "suffix" in low) and low.endswith(".json")

    def finalize_index(self) -> None:
        self._strict_keys = sorted(self.roman_strict.keys())
        self._compact_keys = sorted(self.roman_compact.keys())
        self._loose_keys = sorted(self.roman_loose.keys())
        self._loose_compact_keys = sorted(self.loose_compact.keys())

    def load_path(self, path: Union[str, Path]) -> int:
        p = Path(path)
        files = [p] if p.is_file() else [fp for fp in sorted(p.glob("*.json")) if not self._is_affix_inventory_file(fp)]
        for fp in files:
            with fp.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                items = data.get("entries") or data.get("words") or data.get("data") or list(data.values())
            else:
                continue
            for item in items:
                if isinstance(item, dict) and (item.get("word") or item.get("base_word") or item.get("headword")):
                    self.add_entry(item)

        self.finalize_index()
        return len(self.entries)

    def decompose(self, word: str, max_results: int = 3) -> List[Dict[str, Any]]:
        raw = word.strip()
        if not raw:
            return []
        if not re.search(r"[\u0900-\u097F]", raw):
            raw = bodo_roman_to_devanagari(raw)
        return decompose_bodo_word(
            raw,
            known_roots=self.dev_exact,
            suffix_inventory=self.suffix_inventory,
            prefix_inventory=self.prefix_inventory,
            known_pos=self.dev_pos,
            max_results=max_results,
        )

    def _decompose_roman_fallback(self, q_strict: str) -> List[Tuple[List[int], Dict[str, Any]]]:
        """Try stripping Roman suffix or prefix forms when direct IME transliteration misses schwa/apostrophes."""
        if not q_strict or " " in q_strict:
            return []

        hits: List[Tuple[List[int], Dict[str, Any]]] = []
        seen_stems: Set[str] = set()

        roman_pairs = [
            (nr, rec) for rec in self.suffix_inventory.records
            for rv in rec.get("r", []) if len(nr := normalize_bodo_roman(rv)) >= 2
        ]
        roman_pairs.sort(key=lambda x: len(x[0]), reverse=True)

        for rsuf, rec in roman_pairs:
            if len(q_strict) <= len(rsuf) + 1 or not q_strict.endswith(rsuf):
                continue
            rstem = q_strict[: -len(rsuf)]
            if rstem in seen_stems:
                continue
            idxs = self.roman_strict.get(rstem, []) or self.roman_loose.get(roman_to_loose_key(rstem), [])
            if not idxs:
                continue
            seen_stems.add(rstem)
            stem_word = self._entry_word(self.entries[idxs[0]])
            stem_pos = self.dev_pos.get(stem_word, set())
            suf_summary = self.suffix_inventory.summarize_surface(rec.get("suffix", ""), stem_pos=stem_pos)
            derived_pos = _advance_pos(stem_pos, suf_summary.get("result_pos"))
            hits.append((idxs, {
                "word": q_strict, "stem": stem_word, "stem_found": True,
                "stem_pos": sorted(stem_pos), "derived_pos": sorted(derived_pos), "pos_compatible": True,
                "stem_ipa": bodo_word_to_ipa(stem_word, suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory),
                "stem_r": bodo_text_to_roman_variants(stem_word, suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory),
                "prefixes": [], "suffixes": [suf_summary],
                "formula": f"{stem_word} + {suf_summary['suffix']}",
            }))
            if len(hits) >= 3:
                return hits

        pref_pairs = [
            (nr, rec) for rec in self.prefix_inventory.records
            for rv in rec.get("r", []) if len(nr := normalize_bodo_roman(rv)) >= 2
        ]
        pref_pairs.sort(key=lambda x: len(x[0]), reverse=True)

        for rpref, rec in pref_pairs:
            if len(q_strict) <= len(rpref) + 1 or not q_strict.startswith(rpref):
                continue
            rstem = q_strict[len(rpref):]
            if rstem in seen_stems:
                continue
            idxs = self.roman_strict.get(rstem, []) or self.roman_loose.get(roman_to_loose_key(rstem), [])
            if not idxs:
                continue
            stem_word = self._entry_word(self.entries[idxs[0]])
            cat = rec.get("category")
            if cat == "numeral_definitive" and not (stem_word in BODO_CARDINAL_NUMERALS or is_bodo_numeral(stem_word)):
                continue
            seen_stems.add(rstem)
            stem_pos = self.dev_pos.get(stem_word, set())
            pref_summary = self.prefix_inventory.summarize_surface(
                rec.get("prefix", ""), preferred_category=cat, stem_pos=stem_pos
            )
            derived_pos = _advance_pos(stem_pos, rec.get("result_pos"))
            hits.append((idxs, {
                "word": q_strict, "stem": stem_word, "stem_found": True,
                "stem_pos": sorted(stem_pos), "derived_pos": sorted(derived_pos), "pos_compatible": True,
                "stem_ipa": bodo_word_to_ipa(stem_word, suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory),
                "stem_r": bodo_text_to_roman_variants(stem_word, suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory),
                "prefixes": [pref_summary], "suffixes": [],
                "formula": f"{pref_summary['prefix']} + {stem_word}",
            }))
            if len(hits) >= 3:
                break

        return hits

    @staticmethod
    def _decomp_match_type(d: Dict[str, Any]) -> str:
        if d.get("prefixes") and d.get("suffixes"):
            return "affix_decomposed"
        return "prefix_decomposed" if d.get("prefixes") else "suffix_decomposed"

    def search(self, query: str, limit: int = 10, max_dist: int = 2) -> Dict[str, Any]:
        raw_q = query.strip()
        if not raw_q:
            return {"query": raw_q, "devanagari_guess": "", "morphology": [], "results": []}

        if self.entries and not self._strict_keys and self.roman_strict:
            self.finalize_index()

        is_devanagari = bool(re.search(r"[\u0900-\u097F]", raw_q))
        best_scores: Dict[int, Tuple[int, str]] = {}
        decomp_by_idx: Dict[int, Dict[str, Any]] = {}
        morphology: List[Dict[str, Any]] = []

        def record(indices: Sequence[int], score: int, match_type: str, decomp: Optional[Dict[str, Any]] = None) -> None:
            for i in indices:
                if i not in best_scores or score > best_scores[i][0]:
                    best_scores[i] = (score, match_type)
                    if decomp is not None:
                        decomp_by_idx[i] = decomp
                    elif i in decomp_by_idx and score > 89:
                        decomp_by_idx.pop(i, None)

        dev_guess = ""
        if is_devanagari:
            norm_dev = normalize_bodo(raw_q)
            norm_dev_c = self._compact(norm_dev)
            dev_guess = norm_dev
            record(self.dev_exact.get(norm_dev, []), 100, "exact_devanagari")
            if norm_dev_c:
                record(self.dev_compact.get(norm_dev_c, []), 95, "exact_devanagari")
            if " " not in norm_dev:
                morphology = decompose_bodo_word(
                    norm_dev, known_roots=self.dev_exact, suffix_inventory=self.suffix_inventory,
                    prefix_inventory=self.prefix_inventory, known_pos=self.dev_pos, max_results=3,
                )
                for d in morphology:
                    if d["stem_found"]:
                        record(self.dev_exact.get(d["stem"], []), 89, self._decomp_match_type(d), decomp=d)
            for k, idxs in self.dev_exact.items():
                if k.startswith(norm_dev) and k != norm_dev:
                    record(idxs, 86, "prefix_devanagari")
            if norm_dev_c:
                for k, idxs in self.dev_compact.items():
                    if k.startswith(norm_dev_c) and k != norm_dev_c:
                        record(idxs, 84, "prefix_devanagari")
        else:
            q_low = raw_q.lower()
            q_strict = normalize_bodo_roman(raw_q)
            q_strict_c = self._compact(q_strict)
            q_loose = roman_to_loose_key(raw_q)
            q_loose_c = self._compact(q_loose)
            dev_guess = normalize_bodo(bodo_roman_to_devanagari(raw_q))
            dev_guess_c = self._compact(dev_guess)

            record(self.roman_exact.get(q_low, []), 100, "exact_roman")
            if q_strict:
                record(self.roman_strict.get(q_strict, []), 96, "normalized_roman")
            if q_strict_c:
                record(self.roman_compact.get(q_strict_c, []), 95, "normalized_roman")
            if dev_guess:
                record(self.dev_exact.get(dev_guess, []), 94, "transliterated_exact")
            if dev_guess_c:
                record(self.dev_compact.get(dev_guess_c, []), 92, "transliterated_exact")
            if q_loose:
                record(self.roman_loose.get(q_loose, []), 88, "phonetic_match")
            if q_loose_c:
                record(self.loose_compact.get(q_loose_c, []), 87, "phonetic_match")

            if dev_guess and " " not in dev_guess:
                for d in decompose_bodo_word(
                    dev_guess, known_roots=self.dev_exact, suffix_inventory=self.suffix_inventory,
                    prefix_inventory=self.prefix_inventory, known_pos=self.dev_pos, max_results=3,
                ):
                    if d["stem_found"]:
                        morphology.append(d)
                        record(self.dev_exact.get(d["stem"], []), 85, self._decomp_match_type(d), decomp=d)
                if not morphology and q_strict:
                    for idxs, d in self._decompose_roman_fallback(q_strict):
                        morphology.append(d)
                        record(idxs, 84, self._decomp_match_type(d), decomp=d)

            if q_strict and len(q_strict) >= 2:
                for sk in self._strict_keys:
                    if sk.startswith(q_strict) and sk != q_strict:
                        record(self.roman_strict[sk], 80 + max(0, 6 - (len(sk) - len(q_strict))), "prefix_roman")
            if q_strict_c and len(q_strict_c) >= 2:
                for ck in self._compact_keys:
                    if ck.startswith(q_strict_c) and ck != q_strict_c:
                        record(self.roman_compact[ck], 78 + max(0, 6 - (len(ck) - len(q_strict_c))), "prefix_roman")

            strong_hits = sum(1 for sc, _ in best_scores.values() if sc >= 85)
            if strong_hits < limit and len(q_strict_c) >= 3:
                eff_dist = 1 if len(q_strict_c) <= 4 else max_dist
                for ck in self._compact_keys:
                    if abs(len(ck) - len(q_strict_c)) > eff_dist:
                        continue
                    d = _levenshtein(q_strict_c, ck, eff_dist)
                    if 0 < d <= eff_dist:
                        record(self.roman_compact[ck], max(65, 84 - d * 8), f"fuzzy_strict_d{d}")
                for lck in self._loose_compact_keys:
                    if abs(len(lck) - len(q_loose_c)) > eff_dist:
                        continue
                    d = _levenshtein(q_loose_c, lck, eff_dist)
                    if 0 < d <= eff_dist:
                        record(self.loose_compact[lck], max(60, 78 - d * 8), f"fuzzy_loose_d{d}")

        ranked = sorted(
            best_scores.items(),
            key=lambda kv: (-kv[1][0], len(self._entry_word(self.entries[kv[0]]))),
        )[:limit]

        results: List[Dict[str, Any]] = []
        for idx, (score, mtype) in ranked:
            item: Dict[str, Any] = {"score": score, "match_type": mtype, "entry": self.entries[idx]}
            if idx in decomp_by_idx:
                item["decomposition"] = decomp_by_idx[idx]
            results.append(item)

        num_item = self._try_numeral_search_hit(raw_q, is_devanagari, dev_guess, results)
        if num_item is not None:
            insert_at = 0
            while insert_at < len(results) and results[insert_at]["score"] >= num_item["score"]:
                insert_at += 1
            results.insert(insert_at, num_item)
            results = results[:limit]
            if num_item.get("decomposition") and not morphology:
                morphology = [num_item["decomposition"]]

        return {"query": raw_q, "devanagari_guess": dev_guess, "morphology": morphology, "results": results}

    def _try_numeral_search_hit(
        self,
        raw_q: str,
        is_devanagari: bool,
        dev_guess: str,
        existing_results: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Synthesize a dictionary card when query parses as a Bodo numeral/scale/ordinal."""
        _ROMAN_SCALE_ALIASES = {
            "trillion": "ट्रिलियन", "triliyon": "ट्रिलियन",
            "billion": "बिलियन", "biliyon": "बिलियन",
            "million": "मिलियन", "miliyon": "मिलियन",
            "crore": "कौटि", "kwuti": "कौटि", "koti": "कोटि",
            "lakh": "लाख", "arab": "अरब",
        }

        if is_devanagari:
            target = normalize_bodo(raw_q)
        else:
            parts = [
                _ROMAN_SCALE_ALIASES.get(tok.lower(), bodo_roman_word_to_devanagari(tok))
                for tok in raw_q.strip().split()
            ]
            target = normalize_bodo(" ".join(parts))

        if not target:
            return None

        parsed = parse_bodo_numeral(target, prefix_inventory=self.prefix_inventory)
        if parsed is None:
            return None

        for r in existing_results:
            if r["score"] == 100 and self._entry_word(r["entry"]) == target:
                return None

        display_word = target.replace("त्रिलियन", "ट्रिलियन")
        val = parsed["value"]
        fmt = parsed["formatted"]
        en_words = parsed["en_words"]
        is_ord = parsed["ordinal"]
        clf = parsed.get("classifier")
        sys_tag = parsed["scale_system"]

        pos_list = ["ord.", "num."] if is_ord else ["num."]
        en_defs, bo_defs = [], []

        if is_ord:
            en_defs.append(f"{en_words} ({parsed['en_ordinal']})")
            bo_defs.append(f"फारि अनजिमा ({parsed['en_ordinal']})")
        else:
            if clf:
                clf_info = self.prefix_inventory.summarize_surface(clf, preferred_category="numeral_definitive")
                clf_en = clf_info["e"][0] if clf_info.get("e") else f"classifier {clf}-"
                en_defs.append(f"{en_words} ({fmt}) — with {clf_en}")
                bo_defs.append(f"अनजिमा ({fmt}) — सिगां बासेब '{clf}-' जों")
            else:
                en_defs.append(f"{en_words} ({fmt})")
                bo_defs.append(f"अनजिमा ({fmt})")

            if sys_tag == "indian" and val >= 100_000:
                en_defs.append(f"International equivalent: {_int_to_en_words(val, indian_style=False)} ({fmt})")
            elif sys_tag == "international" and 1_000_000 <= val < 10_000_000_000:
                en_defs.append(f"Indian scale equivalent: {_int_to_en_words(val, indian_style=True)}")

        ipa = bodo_text_to_ipa(display_word, suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory)
        r_vars = bodo_text_to_roman_variants(
            display_word, profiles=("standard", "phonetic"),
            suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory,
        )

        decomp = None
        if " " not in display_word and (clf or is_ord):
            d_list = decompose_bodo_word(
                display_word, known_roots=self.dev_exact,
                suffix_inventory=self.suffix_inventory, prefix_inventory=self.prefix_inventory,
                known_pos=self.dev_pos, max_results=1,
            )
            if d_list:
                decomp = d_list[0]

        item: Dict[str, Any] = {
            "score": 99,
            "match_type": "numeral_parsed",
            "entry": {
                "word": display_word, "ipa": ipa, "r": r_vars, "pos": pos_list,
                "b": bo_defs, "e": en_defs, "section": "Numerals & Scales",
                "source": "g2p Numeral Engine",
            },
        }
        if decomp is not None:
            item["decomposition"] = decomp
        return item


if __name__ == "__main__":
    # 1. Core G2P phonetic tests
    samples = [
        "मोजां", "गोहोम", "बिहोमायारि", "बर'", "अब'दान",
        "दानख्ल", "जाथ्र", "ओंखारस्र", "अग्र", "आजइ",
        "लाहरनाय", "लाहरनायखौबो", "बोजबनाय", "जासननाय", "लोंदलाबनाय", "मावदलुननाय",
        "अखन्दा", "अगन्द", "अगरबाद", "अकालतनामा", "अनद्ला",
        "नाथाय", "थाखाय", "गोजौवै",
    ]
    print("=== 1. G2P Forward Tests ===")
    for w in samples:
        print(f"{w:16} ->", bodo_text_to_g2p(w, roman_profiles=("standard", "phonetic")))

    # 2. POS-aware decomposition & Indeclinable Shield tests
    demo_roots = {"थां", "जोमै", "आं", "नों", "ला", "गोजौ", "मोजां", "मानसि", "फुर", "रान"}
    demo_pos = {
        "थां": ["verb"], "ला": ["verb"], "जोमै": ["noun"], "मानसि": ["noun"],
        "आं": ["pronoun"], "नों": ["pronoun"], "गोजौ": ["adjective"],
        "मोजां": ["adjective"], "फुर": ["verb"], "रान": ["verb"],
    }
    print("\n=== 2. POS-Aware & Slot-Ordered Decomposition Tests ===")
    for test_w in ["नाथाय", "थाखाय", "थाङा", "जोमैआ", "थांनो", "आंनो", "लाहरनायखौबो", "नोंथांमोनखौबो", "गोजौवै", "गुफुर"]:
        res = decompose_bodo_word(test_w, known_roots=demo_roots, known_pos=demo_pos, max_results=1)
        if not res:
            print(f"{test_w:16} -> [SHIELDED / ATOMIC]")
        else:
            r0 = res[0]
            s_gloss = [s["e"][0] if s["e"] else s["suffix"] for s in r0["suffixes"]]
            print(f"{test_w:16} -> {r0['formula']}  | {r0['stem_pos']} -> {r0['derived_pos']} | sfx={s_gloss}")

    # 3. BihungSearchIndex parity tests (Numeral synthesis + Roman prefix/suffix + Fuzzy)
    print("\n=== 3. BihungSearchIndex Parity Tests ===")
    idx = BihungSearchIndex()
    for word, pos in demo_pos.items():
        idx.add_entry({"word": word, "pos": pos})
    idx.finalize_index()

    for q in ["नैजिथाम", "सासे", "थामथि", "dathang", "mwjang", "mojang"]:
        out = idx.search(q, limit=2)
        top = out["results"][0] if out["results"] else None
        if top:
            print(f"{q:12} -> {top['entry'].get('word')} ({top['match_type']}, score={top['score']})")
        else:
            print(f"{q:12} -> [no hit]")
