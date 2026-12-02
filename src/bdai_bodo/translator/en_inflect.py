from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, Optional, Tuple

from .resources import EXISTING_DETERMINER_STARTS

_IRREGULAR_PLURALS: Dict[str, str] = {
    "man": "men", "woman": "women", "child": "children", "person": "people",
    "foot": "feet", "tooth": "teeth", "mouse": "mice", "ox": "oxen",
    "fish": "fish", "sheep": "sheep", "deer": "deer", "cattle": "cattle",
    "rice": "rice", "water": "water", "grass": "grass", "milk": "milk",
    "money": "money", "time": "time",
}


def indefinite_article_for(phrase: str) -> str:
    w = phrase.strip().lower()
    if not w:
        return "a"
    if w.startswith(("honest", "hour", "heir", "honor", "honour")):
        return "an"
    if w.startswith(("uni", "use", "eur", "one ")):
        return "a"
    return "an" if w[0] in "aeiou" else "a"


def add_definite_the(
    np_text: str,
    feat: Dict[str, Any],
    no_the_nouns: FrozenSet[str],
    is_pronoun: bool = False,
) -> str:
    if is_pronoun or not np_text:
        return np_text
    low = np_text.strip().lower()
    if low.startswith(EXISTING_DETERMINER_STARTS) or low in no_the_nouns:
        return np_text
    if feat.get("plural") or (np_text[0].isupper() and " " not in np_text):
        return np_text
    if feat.get("case") == "NOM":
        return f"the {np_text}"
    return np_text


def pluralize_en_noun(noun: str) -> str:
    w = noun.strip()
    if not w:
        return w
    if " " in w:
        if any(p in f" {w.lower()} " for p in (" of ", " in ", " on ", " at ", " to ", " for ", " with ", " by ", " from ")):
            return w
        head_prefix, last_tok = w.rsplit(" ", 1)
        return f"{head_prefix} {pluralize_en_noun(last_tok)}"
    low = w.lower()
    if low in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[low]
    if low.endswith(("s", "sh", "ch", "x", "z")):
        return w + "es"
    if len(low) > 2 and low.endswith("y") and low[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def clean_primary_gloss(raw_e: Any, is_verb: bool = False) -> str:
    first = str(raw_e[0]) if (isinstance(raw_e, list) and raw_e) else str(raw_e or "")
    first = re.split(r"[;]", first)[0].strip()
    no_paren = re.sub(r"\s*\([^)]*\)", "", first).strip()
    if no_paren:
        first = no_paren
    first = first.split(",")[0].strip().rstrip(".")
    if is_verb and first.lower().startswith("to "):
        first = first[3:].strip()
    return first


class EnglishInflector:
    """Inflects English verbs and renders Bodo grammatical features into (aux, verb_rest)."""

    def __init__(self, irregular_verbs: Dict[str, Tuple[str, str, str, str]]) -> None:
        self.irregular_verbs = irregular_verbs

    def inflect_verb(self, base_phrase: str, form: str) -> str:
        cleaned = base_phrase.strip()
        if cleaned.lower().startswith("to "):
            cleaned = cleaned[3:].strip()
        if not cleaned:
            return ""
        parts = cleaned.split(" ", 1)
        v = parts[0].lower()
        rest = (" " + parts[1]) if len(parts) > 1 else ""

        if v in self.irregular_verbs:
            v_3sg, v_past, v_pp, v_ing = self.irregular_verbs[v]
            mapping = {"base": v, "3sg": v_3sg, "past": v_past, "pp": v_pp, "ing": v_ing}
            return mapping.get(form, v) + rest

        if form == "base":
            return v + rest
        if form == "3sg":
            if v.endswith(("s", "sh", "ch", "x", "z", "o")):
                return v + "es" + rest
            if len(v) > 2 and v.endswith("y") and v[-2] not in "aeiou":
                return v[:-1] + "ies" + rest
            return v + "s" + rest
        if form in ("past", "pp"):
            if v.endswith("e"):
                return v + "d" + rest
            if len(v) > 2 and v.endswith("y") and v[-2] not in "aeiou":
                return v[:-1] + "ied" + rest
            return v + "ed" + rest
        if form == "ing":
            if v.endswith("ie"):
                return v[:-2] + "ying" + rest
            if v.endswith("e") and not v.endswith("ee"):
                return v[:-1] + "ing" + rest
            return v + "ing" + rest
        return v + rest

    def render_verb_en(
        self,
        stem: str,
        stem_gloss: str,
        feat: Dict[str, Any],
        subj_person: int = 3,
        subj_num: str = "sg",
        cond_style: str = "type1",
        prefer_simple_past: bool = False,
        caus_obj: Optional[str] = None,
    ) -> Tuple[Optional[str], str]:
        """Render verb as (auxiliary_or_None, rest) to support clean WH and Yes/No inversion."""
        v = (stem_gloss or stem).strip()
        if v.lower().startswith("to "):
            v = v[3:].strip()

        be_pres = "am" if (subj_person == 1 and subj_num == "sg") else ("are" if (subj_num == "pl" or subj_person == 2) else "is")
        be_past = "were" if (subj_num == "pl" or subj_person == 2) else "was"
        have_pres = "has" if (subj_person == 3 and subj_num == "sg") else "have"
        do_pres = "does" if (subj_person == 3 and subj_num == "sg") else "do"

        if stem in ("दं", "दङ", "दों") and feat.get("role") == "verb":
            return (be_past if feat.get("tense") == "past" else be_pres, "")
        if stem == "दंमोन":
            return (be_past, "")
        if stem in ("गैया", "गै"):
            return (be_pres, "no longer available" if feat.get("neg") == "neg_cess" else "not")
        if stem == "नङा":
            return (be_pres, "not")
        if stem == "नङामोन":
            return (be_past, "not")
        if stem == "नाङा":
            v = "need"

        passive = feat.get("voice") == "passive"
        causative = feat.get("causative", False)
        tense = feat.get("tense")
        aspect = feat.get("aspect")
        mood = feat.get("mood")
        neg = feat.get("neg")
        mods = feat.get("modifiers", [])

        if causative and not passive:
            if stem == "जा":
                v = "feed"
            elif stem == "नु":
                v = "show"
            else:
                obj_part = f" {caus_obj}" if caus_obj else ""
                inner_v = self.inflect_verb(v, "base")
                v = f"{'let' if stem in ('थां', 'हाब', 'फै') else 'make'}{obj_part} {inner_v}"

        inf = self.inflect_verb
        aux: Optional[str] = None
        rest = ""

        if neg == "neg_imp":
            aux, rest = "do", f"not {inf(v, 'base')}"
        elif mood == "infinitive":
            aux, rest = None, f"to {inf(v, 'base')}"
        elif mood == "prospective_q":
            aux, rest = "will", inf(v, "base")
        elif mood == "conj_part":
            aux, rest = None, f"{inf(v, 'ing')} and"
        elif mood == "worthy":
            aux, rest = None, f"worth {inf(v, 'ing')}"
        elif mood == "if_past_perf":
            aux, rest = "had", inf(v, "pp")
        elif mood == "if_cond":
            if neg:
                aux, rest = do_pres, f"not {inf(v, 'base')}"
            elif cond_style == "type2":
                aux, rest = None, ("were" if (v == "be" or stem == "जा") else inf(v, "past"))
            else:
                aux, rest = None, inf(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
        elif mood == "although":
            aux, rest = (do_pres, f"not {inf(v, 'base')}") if neg else (None, inf(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base"))
        elif mood in ("until", "as_long_as"):
            aux, rest = None, inf(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
        elif mood == "because_clause":
            aux, rest = None, inf(v, "past")
        elif mood == "imperative":
            aux, rest = None, inf(v, "base")
        elif mood == "optative":
            aux, rest = "may", inf(v, "base")
        elif mood == "hortative":
            aux, rest = None, f"let {'us' if subj_num == 'pl' else 'me'} {inf(v, 'base')}"
        elif mood == "can":
            aux, rest = "can", inf(v, "base")
        elif mood == "cannot":
            aux, rest = "cannot", inf(v, "base")
        elif mood == "could":
            aux, rest = "could", inf(v, "base")
        elif mood == "could_have":
            aux, rest = "could", f"have {inf(v, 'pp')}"
        elif mood == "possibility":
            aux, rest = "may", (f"be {inf(v, 'pp')}" if passive else inf(v, "base"))
        elif mood == "possibility_past":
            aux, rest = "could", f"have {inf(v, 'pp')}"
        elif mood == "obligative":
            aux, rest = "should", (f"be {inf(v, 'pp')}" if passive else inf(v, "base"))
        elif mood == "obligative_neg":
            aux, rest = "should", f"not {inf(v, 'base')}"
        elif mood == "obligative_past":
            aux, rest = "should", f"have {inf(v, 'pp')}"
        elif mood == "obligative_fut":
            aux, rest = "must", inf(v, "base")
        elif mood == "imminent":
            aux, rest = be_pres, f"about to {inf(v, 'base')}"
        elif mood == "conditional":
            if cond_style == "type2":
                aux, rest = "would", (f"be {inf(v, 'pp')}" if passive else inf(v, "base"))
            else:
                aux, rest = "would", (f"have been {inf(v, 'pp')}" if passive else f"have {inf(v, 'pp')}")
        elif mood == "future_neg":
            aux, rest = "will", f"not {inf(v, 'base')}"
        elif neg in ("neg_past_perf", "neg_past"):
            aux, rest = "did", f"not {inf(v, 'base')}"
        elif neg == "neg_perf":
            aux, rest = have_pres, f"not yet {inf(v, 'pp')}"
        elif neg == "neg_emph":
            aux, rest = "will", f"not {inf(v, 'base')}"
        elif neg == "neg_cess":
            aux, rest = "will", f"no longer {inf(v, 'base')}"
        elif neg == "neg_pres":
            aux, rest = do_pres, f"not {inf(v, 'base')}"
        elif neg == "neg_nonfin":
            aux, rest = None, f"without {inf(v, 'ing')}"
        elif neg == "never_before":
            aux, rest = None, f"never {inf(v, 'pp')} before"
        elif passive:
            v_pp = inf(v, "pp")
            if tense == "future":
                aux, rest = "will", f"be {v_pp}"
            elif tense == "past" and aspect == "perf":
                aux, rest = "had", f"been {v_pp}"
            elif tense == "past" and aspect == "prog":
                aux, rest = be_past, f"being {v_pp}"
            elif tense == "past":
                aux, rest = be_past, v_pp
            elif aspect == "perf":
                aux, rest = (be_past, v_pp) if prefer_simple_past else (have_pres, f"been {v_pp}")
            elif aspect == "prog":
                aux, rest = be_pres, f"being {v_pp}"
            else:
                aux, rest = be_pres, v_pp
        else:
            if tense == "future" and aspect == "perf_prog":
                aux, rest = "will", f"have been {inf(v, 'ing')}"
            elif tense == "future" and aspect == "prog":
                aux, rest = "will", f"be {inf(v, 'ing')}"
            elif tense == "future" and aspect == "perf":
                aux, rest = "will", f"have {inf(v, 'pp')}"
            elif tense == "future":
                aux, rest = "will", inf(v, "base")
            elif tense == "past" and aspect == "perf_prog":
                aux, rest = "had", f"been {inf(v, 'ing')}"
            elif tense == "past" and aspect == "perf":
                aux, rest = "had", inf(v, "pp")
            elif tense == "past" and aspect == "prog":
                aux, rest = be_past, inf(v, "ing")
            elif tense == "past" and aspect == "habit":
                aux, rest = None, f"used to {inf(v, 'base')}"
            elif tense == "past":
                aux, rest = None, inf(v, "past")
            elif aspect == "perf_prog":
                aux, rest = have_pres, f"been {inf(v, 'ing')}"
            elif aspect == "perf":
                aux, rest = (None, inf(v, "past")) if prefer_simple_past else (have_pres, inf(v, "pp"))
            elif aspect == "prog":
                aux, rest = be_pres, inf(v, "ing")
            elif tense == "present":
                aux, rest = None, inf(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
            else:
                aux, rest = None, inf(v, "base")

        if "already" in mods and "already" not in rest and tense != "future":
            rest = f"already {rest}" if rest else "already"
        if "more" in mods:
            suffix = "any more" if (neg or mood in ("cannot", "obligative_neg", "future_neg")) else "more"
            rest = f"{rest} {suffix}".strip()
        if "again" in mods:
            rest = f"{rest} again".strip()
        if "completely" in mods:
            rest = f"{rest} completely".strip()
        if "secretly" in mods:
            rest = f"secretly {rest}".strip()
        if "first" in mods:
            rest = f"{rest} first".strip()
        if "mutually" in mods:
            rest = f"{rest} each other".strip()

        return aux, rest