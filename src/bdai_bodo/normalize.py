from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

APOSTROPHES = {"'", "\u02bc", "\u2019", "\u2018"}
_SUPERSCRIPT_TRAIL_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+$")

# Maps any POS label (brx_en_lookup full names, Bihung abbreviations, or UPOS)
# -> (canonical_short_pos_for_mt, universal_dependencies_upos)
POS_CANONICAL_MAP: Dict[str, Tuple[str, str]] = {
    "n": ("n.", "NOUN"),
    "noun": ("n.", "NOUN"),
    "propn": ("n.", "PROPN"),
    "v": ("v.", "VERB"),
    "verb": ("v.", "VERB"),
    "vt": ("v.", "VERB"),
    "vi": ("v.", "VERB"),
    "v.t": ("v.", "VERB"),
    "v.i": ("v.", "VERB"),
    "v.aux": ("v.aux.", "AUX"),
    "aux": ("v.aux.", "AUX"),
    "adj": ("adj.", "ADJ"),
    "adjective": ("adj.", "ADJ"),
    "adv": ("adv.", "ADV"),
    "adverb": ("adv.", "ADV"),
    "pron": ("pron.", "PRON"),
    "pronoun": ("pron.", "PRON"),
    "conj": ("conj.", "CCONJ"),
    "conjunction": ("conj.", "CCONJ"),
    "cconj": ("conj.", "CCONJ"),
    "sconj": ("conj.", "SCONJ"),
    "prep": ("postp.", "ADP"),
    "preposition": ("postp.", "ADP"),
    "postp": ("postp.", "ADP"),
    "postposition": ("postp.", "ADP"),
    "adp": ("postp.", "ADP"),
    "interj": ("interj.", "INTJ"),
    "interjection": ("interj.", "INTJ"),
    "excl": ("interj.", "INTJ"),
    "exclamation": ("interj.", "INTJ"),
    "intj": ("interj.", "INTJ"),
    "part": ("part.", "PART"),
    "particle": ("part.", "PART"),
    "num": ("num.", "NUM"),
    "numeral": ("num.", "NUM"),
    "ord": ("ord.", "ADJ"),
    "det": ("det.", "DET"),
    "determiner": ("det.", "DET"),
    "phr": ("phr.", "X"),
    "phrase": ("phr.", "X"),
    "idiom": ("idiom", "X"),
    "wh": ("wh.", "PRON"),
}


def normalize_bodo(text: str) -> str:
    """NFC-normalize Bodo text and unify apostrophes to U+02BC."""
    out = unicodedata.normalize("NFC", text.strip())
    for ap in APOSTROPHES:
        out = out.replace(ap, "\u02bc")
    return out


def strip_homonym_superscript(word: str) -> str:
    """Remove trailing superscript markers like 'आवा⁶' -> 'आवा'."""
    return _SUPERSCRIPT_TRAIL_RE.sub("", word).strip()


def split_headword_variants(raw_headword: str) -> Tuple[str, List[str]]:
    """Split slash-combined headwords into (primary_word, all_normalized_variants).

    Handles both single-word alternates ('आगला / आग्ला' -> 'आगला', ['आगला', 'आग्ला'])
    and multi-word tail alternates ('अद्ला मोसा / मुसा' -> 'अद्ला मोसा', ['अद्ला मोसा', 'अद्ला मुसा']).
    """
    cleaned = strip_homonym_superscript(normalize_bodo(raw_headword))
    if "/" not in cleaned:
        return cleaned, [cleaned] if cleaned else []

    raw_parts = [strip_homonym_superscript(p.strip()) for p in cleaned.split("/") if p.strip()]
    if not raw_parts:
        return "", []

    primary = raw_parts[0]
    primary_toks = primary.split()
    variants: List[str] = [primary]

    for part in raw_parts[1:]:
        if len(primary_toks) > 1 and " " not in part:
            expanded = " ".join(primary_toks[:-1] + [part])
            if expanded not in variants:
                variants.append(expanded)
        elif part not in variants:
            variants.append(part)

    return primary, variants


def normalize_pos_tag(raw_tag: str) -> Tuple[str, str]:
    """Return (short_mt_pos, upos) for any raw POS string."""
    key = raw_tag.strip().lower().rstrip(".")
    if not key:
        return "", ""
    if key in POS_CANONICAL_MAP:
        return POS_CANONICAL_MAP[key]
    return raw_tag.strip(), "X"


def normalize_pos_list(raw_pos: Any) -> Tuple[List[str], List[str]]:
    """Normalize a string or list of POS labels into deduplicated (short_pos_list, upos_list)."""
    if isinstance(raw_pos, str):
        raw_items = [raw_pos]
    elif isinstance(raw_pos, list):
        raw_items = [str(x) for x in raw_pos if x]
    else:
        raw_items = []

    short_out: List[str] = []
    upos_out: List[str] = []
    for item in raw_items:
        short_p, upos_p = normalize_pos_tag(item)
        if short_p and short_p not in short_out:
            short_out.append(short_p)
        if upos_p and upos_p not in upos_out:
            upos_out.append(upos_p)
    return short_out, upos_out


def normalize_lexicon_entry(
    raw_entry: Dict[str, Any],
    headword_key: Optional[str] = None,
    source_name: str = "",
) -> Optional[Dict[str, Any]]:
    """Normalize an entry from either brx_en_lookup.json or Bihung JSON into one canonical schema."""
    raw_word = str(raw_entry.get("word") or headword_key or "").strip()
    if not raw_word:
        return None

    primary_word, slash_variants = split_headword_variants(raw_word)
    if not primary_word:
        return None

    # Merge explicit variants if already present
    variants: List[str] = list(slash_variants)
    for v in raw_entry.get("variants") or []:
        nv = strip_homonym_superscript(normalize_bodo(str(v)))
        if nv and nv not in variants:
            variants.append(nv)

    # Normalize top-level POS + UPOS
    raw_pos = raw_entry.get("pos", raw_entry.get("p", []))
    pos_list, upos_list = normalize_pos_list(raw_pos)

    # Normalize and deduplicate senses
    raw_senses = raw_entry.get("senses")
    clean_senses: List[Dict[str, Any]] = []
    seen_senses = set()
    if isinstance(raw_senses, list):
        for sn in raw_senses:
            if not isinstance(sn, dict):
                continue
            sn_pos, sn_upos = normalize_pos_tag(str(sn.get("pos") or ""))
            sn_gloss = str(sn.get("gloss") or "").strip()
            sn_e = sn.get("e") or []
            if isinstance(sn_e, str):
                sn_e = [sn_e]
            sig = (sn_gloss.lower(), sn_pos, tuple(sn_e))
            if sig in seen_senses:
                continue
            seen_senses.add(sig)

            sense_obj: Dict[str, Any] = {
                "gloss": sn_gloss,
                "pos": sn_pos,
                "upos": sn_upos,
                "e": list(sn_e),
            }
            for opt_k in ("word_type", "grammar", "affix"):
                if sn.get(opt_k):
                    sense_obj[opt_k] = sn[opt_k]
            clean_senses.append(sense_obj)

            # Backfill top-level POS list with secondary sense POS tags for homonym awareness
            if sn_pos and sn_pos not in pos_list:
                pos_list.append(sn_pos)
            if sn_upos and sn_upos not in upos_list:
                upos_list.append(sn_upos)

    # Bridge top-level "gloss" -> "mt" so BodoDraftTranslator uses clean MT glosses automatically
    mt_gloss = str(raw_entry.get("mt") or raw_entry.get("gloss") or "").strip()

    # Preserve idiom / echo-word / grammar metadata cleanly
    word_type = str(raw_entry.get("word_type") or "").strip()
    is_idiom = "idiom" in word_type.lower() or "idiom" in pos_list
    if is_idiom and "idiom" not in pos_list and not pos_list:
        pos_list.append("idiom")

    raw_r = raw_entry.get("r", [])
    roman_list = [str(x).strip() for x in raw_r if str(x).strip()] if isinstance(raw_r, list) else (
        [raw_r.strip()] if isinstance(raw_r, str) and raw_r.strip() else []
    )
    raw_e = raw_entry.get("e", [])
    en_list = [str(x).strip() for x in raw_e if str(x).strip()] if isinstance(raw_e, list) else (
        [raw_e.strip()] if isinstance(raw_e, str) and raw_e.strip() else []
    )
    raw_b = raw_entry.get("b", [])
    bo_list = [str(x).strip() for x in raw_b if str(x).strip()] if isinstance(raw_b, list) else (
        [raw_b.strip()] if isinstance(raw_b, str) and raw_b.strip() else []
    )

    out: Dict[str, Any] = {
        "word": primary_word,
        "variants": variants[1:] if len(variants) > 1 else [],
        "pos": pos_list,
        "upos": upos_list,
        "mt": mt_gloss,
        "gloss": mt_gloss,
        "r": roman_list,
        "ipa": str(raw_entry.get("ipa") or "").strip(),
        "e": en_list,
        "b": bo_list,
        "source": str(raw_entry.get("source") or raw_entry.get("s") or source_name),
    }

    if clean_senses:
        out["senses"] = clean_senses
    if word_type:
        out["word_type"] = word_type
    if is_idiom:
        out["is_idiom"] = True
    if raw_entry.get("grammar"):
        out["grammar"] = list(raw_entry["grammar"])
    if raw_entry.get("affix"):
        out["affix"] = raw_entry["affix"]
    if raw_entry.get("id") is not None:
        out["id"] = raw_entry["id"]
    if raw_entry.get("section"):
        out["section"] = raw_entry["section"]

    return out