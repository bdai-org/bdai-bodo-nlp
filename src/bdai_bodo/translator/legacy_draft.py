#!/usr/bin/env python3
"""
bodo_mt_draft.py (v5.8) — Offline Bodo (brx) -> English (en) Grammar- & Sense-Aware Draft Translator
for the Bodo Digital Archive Initiative (BDAI).

Zero external dependencies (Python 3.9+ / Python 3.15 compatible).
Grounded in:
  - Dr. Madhuram Boro's Gojou Rawkhanthi (Declension, Conjugation, Voice, Syntax, Idioms)
  - Dr. Swarna Prabha Chainary's Boro Rawkhanthi (Word Order, Case Scrambling, Particles,
    Negation, WH/Interrogatives, Zero Concord, Simple/Complex/Compound Sentences)

Pipeline:
  1. Devanagari NFC normalization & sentence segmentation
  2. Multi-word idiom / phrase / compound-verb / numeral locking
  3. Prefix + Stem + Suffix morphological decomposition (via bodo_g2p)
  4. Grammatical feature decoding (7 cases, 12 tenses, modals, conditionals, causatives,
     passive voice, attached interrogative clitics -ना/-दा, WH-phrases)
  5. Clause-level Bodo SOV -> English SVO assembly with:
     - WH-word fronting & auxiliary inversion (What/Who/Where/When/Why/How/Which/Whose/How much)
     - Clause-final -नो prospective question handling (नों बहा थांनो? -> Where will you go?)
     - Intransitive जा (become/happen) vs. transitive जा (eat) disambiguation
     - Zero-copula insertion (बियो सासे फोरोंगिरि -> He/she is a teacher)
     - Case-driven subject detection (आबैनो आबौवा ओंखाम संदों -> Grandfather is cooking rice for grandmother)
     - Compound modal & tense auxiliaries (-नो हायो, -नो हादोंमोन, -बाय थागोन, -नाय नङा)
     - Causative -हो rendering (make/let + object + V1)
     - Conditionals (Type 1 -ब्ला, Type 2 -ब्ला...-गौमोन, Type 3 -मोनब्ला...-गौमोन, -ब्लाबो)
     - Narration (... होननानै बुंबाय / सोंबाय) & Tag Questions (नङा ना?)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..translit_name import DEVANAGARI_RE, transliterate_proper_noun

_ALPHABET_LETTER_RE = re.compile(r"\b(vowel|consonant)\s+letter\b", re.IGNORECASE)

_DEGREE_ADVERBS: Set[str] = {"जोबोद", "जोबोर", "जोबोदै", "जोबोरै", "बारा", "एसे", "थारैनो", "खूब"}

# Cardinal direction nouns taking locative -हा ("in the east", not "east's")
_DIRECTION_NOUNS: Set[str] = {
    "सान्जा", "सोनाब", "सा", "खोला", "सा-सान्जा", "खोला-सान्जा", "सा-सोनाब", "खोला-सोनाब",
}

# Celestial bodies triggering ओंखार -> "rise" and हाब -> "set"
_CELESTIAL_NOUNS: Set[str] = {"सान", "अखाफोर", "हाथर्खि", "अलंबार", "आसखि"}

# Unique English nouns/directions that always take "the" even without Bodo -आ
_UNIQUE_THE_NOUNS: Set[str] = {"sun", "moon", "sky", "earth", "east", "west", "north", "south", "world"}

# Indefinite pronouns that act as direct object when another explicit subject exists
_INDEF_OBJ_PRONOUNS: Set[str] = {"जेबो", "माबा", "रावबो", "बयबो"}

# Head nouns that prefer analytic "of" in English even with animate possessors ("story of two rats")
_OF_HEAD_NOUNS: Set[str] = {
    "सलʼ", "गोनांथि", "ओंथि", "जारिमिन", "बाहागो", "महर", "बेसेन", "खौरां", "फोरमायथि", "आसार",
}

# Time stems that naturally take Saxon "'s" in English ("today's rain", "yesterday's news")
_TIME_GENITIVE_STEMS: Set[str] = {"दिनै", "मैया", "गाबोन", "सान", "हर", "दान", "बोछोर", "सम"}

# Animate/human/animal English gloss cues for Saxon "'s" across the full 11k+ lexicon
_ANIMATE_GLOSS_RE = re.compile(
    r"\b(man|woman|boy|girl|child|baby|person|people|human|mother|father|parent|son|daughter|"
    r"brother|sister|uncle|aunt|grandfather|grandmother|husband|wife|bride|groom|friend|enemy|"
    r"teacher|student|pupil|king|queen|prince|princess|leader|chief|god|goddess|priest|doctor|"
    r"farmer|cultivator|worker|writer|poet|singer|player|guest|neighbour|neighbor|hero|thief|"
    r"rat|mouse|cat|dog|cow|bull|ox|buffalo|goat|pig|boar|horse|elephant|tiger|lion|deer|monkey|"
    r"bird|crow|hen|cock|duck|fish|snake|frog|insect|bee|ant|worm|animal)\b",
    re.IGNORECASE,
)

# Abstract/uncountable English glosses that should NOT get "the " after "of" ("importance of contentment")
_ABSTRACT_UNCOUNTABLE_RE = re.compile(
    r"(ment|ness|ity|ance|ence|ship|hood|ism|tion|sion|ury|ing)$",
    re.IGNORECASE,
)
_BARE_ABSTRACT_EN: Set[str] = {
    "contentment", "luxury", "peace", "happiness", "freedom", "love", "life", "death",
    "nature", "music", "poverty", "wealth", "wisdom", "courage", "strength", "health",
    "beauty", "anger", "fear", "hope", "joy", "sorrow", "pain", "work", "sleep", "hunger",
}


def _bodo_orth_variants(word: str) -> List[str]:
    """Generate common Bodo Devanagari spelling equivalents (halant nasals & उ/व glides)."""
    cands: List[str] = []
    v1 = re.sub(r"([नमल])\u094d([जतदकगपबचछस])", r"\1\2", word)
    if v1 != word:
        cands.append(v1)
    v2 = re.sub(r"([नमल])([जतदकगपबचछस])", r"\1" + "\u094d" + r"\2", word)
    if v2 != word:
        cands.append(v2)
    if "उ" in word:
        cands.append(word.replace("उ", "व"))
    if "व" in word:
        cands.append(word.replace("व", "उ"))
    if len(word) >= 3 and word.endswith("य") and word[-2] in "ाुूेोअआउएओ":
        cands.append(word[:-1] + "इ")
    elif len(word) >= 3 and word.endswith("इ") and word[-2] in "ाुूेोअआउएओ":
        cands.append(word[:-1] + "य")
    return cands


_OOV_CASE_SUFFIXES: List[Tuple[str, str]] = [
    ("निफ्राय", "निफ्राय"),
    ("निख्रुइ", "ख्रुइ"),
    ("निखुइ", "ख्रुइ"),
    ("नियाव", "नियाव"),
    ("खौ", "खौ"),
    ("जों", "जों"),
    ("सिम", "सिम"),
    ("याव", "आव"),
    ("वाव", "आव"),
    ("आव", "आव"),
    ("ाव", "आव"),
    ("नो", "नो"),
    ("नि", "नि"),
    ("आ", "आ"),
]

# =====================================================================
# Core Function Words, Pronouns, WH-Words, Numerals & English Verb Table
# =====================================================================

BUILTIN_PRONOUNS: Dict[str, Dict[str, Any]] = {
    "आं": {"nom": "I", "obj": "me", "gen": "my", "person": 1, "num": "sg"},
    "जों": {"nom": "we", "obj": "us", "gen": "our", "person": 1, "num": "pl"},
    "नों": {"nom": "you", "obj": "you", "gen": "your", "person": 2, "num": "sg"},
    "नोंसोर": {"nom": "you", "obj": "you", "gen": "your", "person": 2, "num": "pl"},
    "नोंथां": {"nom": "you", "obj": "you", "gen": "your", "person": 2, "num": "sg", "hon": True},
    "नोंथांमोन": {"nom": "you", "obj": "you", "gen": "your", "person": 2, "num": "pl", "hon": True},
    "बि": {"nom": "he/she", "obj": "him/her", "gen": "his/her", "person": 3, "num": "sg"},
    "बियो": {"nom": "he/she", "obj": "him/her", "gen": "his/her", "person": 3, "num": "sg"},
    "बिसोर": {"nom": "they", "obj": "them", "gen": "their", "person": 3, "num": "pl"},
    "बिसोरो": {"nom": "they", "obj": "them", "gen": "their", "person": 3, "num": "pl"},
    "बिथां": {"nom": "he/she", "obj": "him/her", "gen": "his/her", "person": 3, "num": "sg", "hon": True},
    "बिथांमोन": {"nom": "they", "obj": "them", "gen": "their", "person": 3, "num": "pl", "hon": True},
    "बे": {"nom": "this", "obj": "this", "gen": "its", "person": 3, "num": "sg"},
    "बेयो": {"nom": "it", "obj": "it", "gen": "its", "person": 3, "num": "sg"},
    "बै": {"nom": "that", "obj": "that", "gen": "that's", "person": 3, "num": "sg"},
    "बैयो": {"nom": "that", "obj": "that", "gen": "that's", "person": 3, "num": "sg"},
    "सोर": {"nom": "who", "obj": "whom", "gen": "whose", "person": 3, "num": "sg", "wh": True},
    "मा": {"nom": "what", "obj": "what", "gen": "of what", "person": 3, "num": "sg", "wh": True},
    "जाय": {"nom": "who", "obj": "whom", "gen": "whose", "person": 3, "num": "sg"},
    "बयबो": {"nom": "everyone", "obj": "everyone", "gen": "everyone's", "person": 3, "num": "sg"},
    "रावबो": {"nom": "nobody", "obj": "anyone", "gen": "nobody's", "person": 3, "num": "sg"},
    "गाव": {"nom": "self", "obj": "oneself", "gen": "one's own", "person": 3, "num": "sg"},
    "जेबो": {"nom": "nothing", "obj": "anything", "gen": "nothing's", "person": 3, "num": "sg"},
}

# WH-interrogative words (all standard & dialectal spelling variants)
# wh_kind: "subj_or_det" (who/what/which), "obj" (whom/what), "adv" (where/when/why/how), "det" (how much/many/whose)
BUILTIN_WH_WORDS: Dict[str, Tuple[str, str]] = {
    "मा": ("what", "what_det"),
    "माखौ": ("what", "obj"),
    "सोर": ("who", "subj"),
    "सोरखौ": ("whom", "obj"),
    "सोरनि": ("whose", "det"),
    "सोरजों": ("with whom", "adv"),
    "सोरनो": ("to whom", "adv"),
    "बबे": ("which", "det"),
    "माबे": ("which", "det"),
    "बबेखौ": ("which one", "obj"),
    "बबेनि": ("from which", "adv"),
    "बबेयाव": ("where", "adv"),
    "बबाव": ("where", "adv"),
    "बहा": ("where", "adv"),
    "बहाय": ("where", "adv"),
    "बहानिफ्राय": ("where ... from", "adv"),
    "माब्ला": ("when", "adv"),
    "माला": ("when", "adv"),
    "मानो": ("why", "adv"),
    "माबोरै": ("how", "adv"),
    "माब्रै": ("how", "adv"),
    "बेसे": ("how much", "det"),
    "बेसेबां": ("how much/many", "det"),
}

# Bodo indefinite pronouns/adverbs formed by WH-word + -बा (someone, something, somewhere, sometimes)
_INDEF_WH_FORMS: Dict[str, Tuple[str, str, Optional[str], str]] = {
    "सोरबा": ("someone", "subject", None, "सोरबा"),
    "सोरखौबा": ("someone", "object", "ACC", "सोरबा"),
    "सोरनोबा": ("to someone", "oblique", "DAT", "सोरबा"),
    "सोरनिबा": ("someone's", "possessive", "GEN", "सोरबा"),
    "सोरजोंबा": ("with someone", "oblique", "INS", "सोरबा"),
    "माखौबा": ("something", "object", "ACC", "माबा"),
    "माजोंबा": ("with something", "oblique", "INS", "माबा"),
    "बहाबा": ("somewhere", "adv", "LOC", "बहाबा"),
    "बहायबा": ("somewhere", "adv", "LOC", "बहाबा"),
    "बबेयावबा": ("somewhere", "adv", "LOC", "बबेयावबा"),
    "बबावबा": ("somewhere", "adv", "LOC", "बबावबा"),
    "माब्लाबा": ("sometimes", "adv", None, "माब्लाबा"),
    "मालाबा": ("sometimes", "adv", None, "मालाबा"),
}

_HEALTH_CUES: Set[str] = {
    "बेराम", "लोमजा", "मुलि", "देहा", "जखम", "गाराय", "हास्फाताल", "डाक्टर", "सानाय",
}

BUILTIN_NUMERALS: Dict[str, str] = {
    "लाथिख\u02bc": "zero", "से": "one", "नै": "two", "थाम": "three",
    "ब्रै": "four", "बा": "five", "द\u02bc": "six", "द": "six",
    "स्नि": "seven", "दाइन": "eight", "गु": "nine", "जि": "ten",
    "जिसे": "eleven", "जिनै": "twelve", "जिथाम": "thirteen",
    "जिब्रै": "fourteen", "जिबा": "fifteen", "नैजि": "twenty",
    "थामजि": "thirty", "ब्रैजि": "forty", "बाजि": "fifty",
    "सेजौ": "one hundred", "रोजा": "thousand",
}

BUILTIN_FUNCTION_WORDS: Dict[str, Tuple[str, str]] = {
    "दं": ("v.aux.", "exist"),
    "दङ": ("v.aux.", "exist"),
    "दों": ("v.aux.", "exist"),
    "दंमोन": ("v.aux.", "existed"),
    "गैया": ("v.aux.", "not exist"),
    "गै": ("v.aux.", "not exist"),
    "नङा": ("v.aux.", "be not"),
    "नङामोन": ("v.aux.", "was not"),
    "नंगौ": ("v.aux.", "be true"),
    "नां": ("v.", "need"),
    "नांगौ": ("v.aux.", "need"),
    "नाङा": ("v.aux.", "need"),
    "आरो": ("conj.", "and"),
    "एबा": ("conj.", "or"),
    "नाथाय": ("conj.", "but"),
    "थेवबो": ("conj.", "however"),
    "दि": ("conj.", "that"),
    "जुदि": ("conj.", "if"),
    "अब्ला": ("adv.", "then"),
    "मानोना": ("conj.", "because"),
    "बिनिखायनो": ("conj.", "therefore"),
    "बेनिखायनो": ("conj.", "therefore"),
    "नङाब्ला": ("conj.", "otherwise"),
    "नङब्ला": ("conj.", "otherwise"),
    "जाहाथे": ("conj.", "so that"),
    "होमब्लासो": ("conj.", "only then"),
    "होनना": ("conj.", "that"),
    "होननानै": ("conj.", "that"),
    "माथो": ("part.", "reportedly"),
    "होनो": ("part.", "reportedly"),
    "थाखाय": ("postp.", "for"),
    "बायदि": ("postp.", "like"),
    "बादि": ("postp.", "like"),
    "लोगोसे": ("postp.", "along with"),
    "अनगायै": ("postp.", "except"),
    "अनगायैबो": ("postp.", "besides"),
    "सोलायै": ("postp.", "instead of"),
    "गेजेराव": ("postp.", "between"),
    "सायाव": ("postp.", "on"),
    "सिङाव": ("postp.", "inside"),
    "सिगां": ("postp.", "before"),
    "सिगांनो": ("postp.", "before"),
    "सिगाङाव": ("postp.", "in front of"),
    "उनाव": ("postp.", "after"),
    "खाथियाव": ("postp.", "near"),
    "बायजोआव": ("postp.", "outside"),
    "सोमोन्दै": ("postp.", "about"),
    "सोमोनदै": ("postp.", "about"),
    "समाव": ("postp.", "when"),
    "धरि": ("postp.", "for"),
    "दारै": ("postp.", "by"),
    "माब्ला": ("adv.", "when"),
    "माला": ("adv.", "when"),
    "मानो": ("adv.", "why"),
    "बबेयाव": ("adv.", "where"),
    "बबाव": ("adv.", "where"),
    "बहा": ("adv.", "where"),
    "बहाय": ("adv.", "where"),
    "माबोरै": ("adv.", "how"),
    "माब्रै": ("adv.", "how"),
    "बेसे": ("det.", "how much"),
    "बेसेबां": ("det.", "how much/many"),
    "जेसेबां": ("adv.", "as much as"),
    "एसेबां": ("adv.", "so much"),
    "जेब्ला": ("adv.", "when"),
    "जेब्लाबो": ("adv.", "always"),
    "अराय": ("adv.", "always"),
    "दा": ("adv.", "now"),
    "दानो": ("adv.", "right now"),
    "दासिमबो": ("adv.", "yet"),
    "दिनै": ("adv.", "today"),
    "फुं": ("n.", "morning"),
    "बेयाव": ("adv.", "here"),
    "सिगांआव": ("adv.", "earlier"),
    "गाबोन": ("adv.", "tomorrow"),
    "मैया": ("adv.", "yesterday"),
    "बैखालि": ("adv.", "that day"),
    "सिगांखालि": ("adv.", "the previous day"),
    "उनखालि": ("adv.", "the next day"),
    "लासै": ("adv.", "slowly"),
    "लासैयै": ("adv.", "slowly"),
    "थाब": ("adv.", "quickly"),
    "गोख्रै": ("adv.", "quickly"),
    "गोख्रोंयै": ("adv.", "hard"),
    "मोजाङै": ("adv.", "well"),
    "अननानै": ("adv.", "please"),
    "थौ": ("interj.", "let's"),
    "नामा": ("part.", "[Q]"),
    "ना": ("part.", "[Q]"),
    "दाबि": ("part.", "perhaps"),
    "औ": ("interj.", "yes"),
    "अउ": ("interj.", "yes"),
    "अहो": ("interj.", "no"),
    "हाबाब": ("interj.", "alas"),
    "बाह": ("interj.", "wow"),
    "आय\u02bc": ("interj.", "oh"),
    "आयौ": ("interj.", "alas"),
    "आहा": ("interj.", "aha"),
    "ऐ": ("interj.", "hey"),
    "नै": ("interj.", "look"),
    "हे": ("interj.", "O"),
    "ओइ": ("interj.", "hello"),
    "लै": ("part.", ""),
    "ब्रा": ("part.", ""),
    "जेरै": ("adv.", "for example"),
    "एरै": ("adv.", "thus"),
    "खायफा": ("det.", "some"),
    "खांयसे": ("det.", "some"),
    "गोबां": ("adj.", "many"),
    "एसे": ("adj.", "a little"),
    "जोबोद": ("adv.", "very"),
    "जोबोर": ("adv.", "very"),
    "मोजां": ("adj.", "good"),
    "गाहाम": ("adj.", "good"),
    "गाज्रि": ("adj.", "bad"),
    "समायना": ("adj.", "beautiful"),
    "गिदिर": ("adj.", "big"),
    "फिसा": ("adj.", "small"),
    "उन्दै": ("adj.", "young"),
    "गोदान": ("adj.", "new"),
    "गोजाम": ("adj.", "old"),
    "गोजौ": ("adj.", "high"),
    "गाहाय": ("adj.", "low"),
    "गुफुर": ("adj.", "white"),
    "गोसोम": ("adj.", "black"),
    "गोजा": ("adj.", "red"),
    "गोरलै": ("adj.", "tender"),
    "गोब्राब": ("adj.", "difficult"),
    "गोरिब": ("adj.", "poor"),
    "थार": ("adj.", "honest"),
    "नंखाय": ("adj.", "false"),
    "सैथो": ("n.", "truth"),
    "असैथो": ("adj.", "untrue"),
    "सम": ("n.", "time"),
    "मुं": ("n.", "name"),
    "ओंखाम": ("n.", "rice"),
    "ओंख्रि": ("n.", "curry"),
    "दै": ("n.", "water"),
    "अखा": ("n.", "rain"),
    "बिजाब": ("n.", "book"),
    "मानसि": ("n.", "person"),
    "सुबुं": ("n.", "person"),
    "गथ\u02bc": ("n.", "child"),
    "फोरोंगिरि": ("n.", "teacher"),
    "फरायसा": ("n.", "student"),
    "फरायसालि": ("n.", "school"),
    "बिमा": ("n.", "mother"),
    "बिफा": ("n.", "father"),
    "आइ": ("n.", "mother"),
    "आयै": ("n.", "mother"),
    "आफा": ("n.", "father"),
    "आबै": ("n.", "grandmother"),
    "आबौ": ("n.", "grandfather"),
    "आदा": ("n.", "elder brother"),
    "बिदा": ("n.", "elder brother"),
    "आबʼ": ("n.", "elder sister"),
    "आगै": ("n.", "younger sister"),
    "बाबु": ("n.", "son"),
    "बाजै": ("n.", "sister-in-law"),
    "फंबाय": ("n.", "younger brother"),
    "मोसौ": ("n.", "cattle"),
    "बिफां": ("n.", "tree"),
    "बिबार": ("n.", "flower"),
    "गांसो": ("n.", "grass"),
    "दाउसिन": ("n.", "bird"),
    "अख्रां": ("n.", "sky"),
    "दैमा": ("n.", "river"),
    "गामि": ("n.", "village"),
    "न\u02bc": ("n.", "house"),
    "नव": ("n.", "house"),
    "लामा": ("n.", "road"),
    "दरजा": ("n.", "door"),
    "हाबा": ("n.", "work"),
    "खामानि": ("n.", "work"),
    "बाथ्रा": ("n.", "word"),
    "फोथार": ("n.", "field"),
    "गियान": ("n.", "knowledge"),
    "मायरं": ("n.", "uncooked rice"),
    "थाखा": ("n.", "rupee"),
    "रां": ("n.", "money"),
    "खोलोम": ("n.", "pen"),
    "इसोर": ("n.", "God"),
    "इंराजि": ("n.", "English"),
    "बर\u02bc": ("n.", "Bodo"),
    "जा": ("v.", "eat"),
    "लों": ("v.", "drink"),
    "थां": ("v.", "go"),
    "फै": ("v.", "come"),
    "फराय": ("v.", "read"),
    "लिर": ("v.", "write"),
    "माव": ("v.", "do"),
    "खालाम": ("v.", "do"),
    "हो": ("v.", "give"),
    "ला": ("v.", "take"),
    "लां": ("v.", "take"),
    "नु": ("v.", "see"),
    "नाय": ("v.", "look"),
    "खोना": ("v.", "hear"),
    "बुं": ("v.", "say"),
    "सों": ("v.", "ask"),
    "सं": ("v.", "cook"),
    "उन्दु": ("v.", "sleep"),
    "खार": ("v.", "run"),
    "थाबाय": ("v.", "walk"),
    "ज\u02bc": ("v.", "sit"),
    "गसं": ("v.", "stand"),
    "था": ("v.", "stay"),
    "मोन": ("v.", "get"),
    "मिथि": ("v.", "know"),
    "मिन्थि": ("v.", "know"),
    "बुजि": ("v.", "understand"),
    "सोलों": ("v.", "learn"),
    "फोरों": ("v.", "teach"),
    "सान": ("v.", "think"),
    "अन": ("v.", "love"),
    "लुबै": ("v.", "want"),
    "हा": ("v.", "can"),
    "दान": ("v.", "cut"),
    "बु": ("v.", "beat"),
    "सिथार": ("v.", "kill"),
    "बुथार": ("v.", "kill"),
    "थै": ("v.", "die"),
    "मोसा": ("v.", "dance"),
    "गेले": ("v.", "play"),
    "गाब": ("v.", "cry"),
    "मिनि": ("v.", "laugh"),
    "हम": ("v.", "catch"),
    "बिर": ("v.", "fly"),
    "सानस्रि": ("v.", "swim"),
    "दुगै": ("v.", "bathe"),
    "खेव": ("v.", "open"),
    "मानि": ("v.", "obey"),
    "फोथाय": ("v.", "believe"),
    "सोलाय": ("v.", "change"),
    "गोरोब": ("v.", "agree"),
    "गिदिं": ("v.", "revolve"),
    "उथ्रि": ("v.", "pass"),
    "थिन": ("v.", "order"),
    "खावलाय": ("v.", "request"),
    "खिन्था": ("v.", "tell"),
    "नाजा": ("v.", "try"),
    "ने": ("v.", "wait"),
    "रथ\u02bc": ("v.", "wait a bit"),
    "आपेल": ("n.", "apple"),
    "आफेल": ("n.", "apple"),
    "थाइजौ": ("n.", "mango"),
    "माबा": ("pron.", "something"),
    "लोमजा": ("v.", "be ill"),
    "बानाय": ("v.", "build"),
    "फालि": ("v.", "celebrate"),
    "सौहै": ("v.", "reach"),
}

# Past-time cue adverbs that shift Bodo -बाय from Present Perfect to Simple Past
PAST_TIME_WORDS: Set[str] = {"मैया", "थांनाय", "सिगांखालि", "बैखालि", "उन्दै"}

# Food/edible objects where जा clearly means "eat" (otherwise intransitive जा = "become/happen/be")
EDIBLE_OBJECTS: Set[str] = {
    "ओंखाम", "ओंख्रि", "फिथाइ", "थाइजौ", "थालिर", "आपेल", "आफेल", "कमला",
    "आनानास", "मैगं", "बेदर", "ना", "आलु", "गांसो", "मुलि", "आदार",
    "मायरं", "गायखेर", "बिदै", "रुटि", "साहा", "पिथा", "दइ",
}

EDIBLE_GLOSS_RE = re.compile(
    r"\b(apple|mango|banana|orange|grape|guava|papaya|pineapple|fruit|rice|bread|roti|"
    r"meat|pork|chicken|beef|mutton|fish|egg|curry|vegetable|potato|food|meal|dish|"
    r"cake|sweet|snack|biscuit|milk|curd|yogurt|tea|medicine|grass|herb)\b",
    re.IGNORECASE,
)

# Inanimate numeral classifiers (when बियो equates to a predicate with one of these, बियो -> "this" / "it")
INANIMATE_CLASSIFIERS: Set[str] = {
    "बार", "गां", "गं", "थं", "थर", "दर", "थ", "फां", "मोन", "गर", "स", "स\u02bc",
    "दाब", "गा", "थाइ", "थाय", "दों", "जाब", "गुर", "खादा", "महन", "खुरै", "गारि",
}

# Singular classifiers that act like English indefinite article "a / an" when paired with से (value=1)
# Includes all surface variants from bodo_prefixes.json (थाइ/थाय, थर/दर, स/स')
ARTICLE_CLASSIFIERS: Set[str] = {
    "सा", "मा", "बार", "गां", "गं", "थं", "थर", "दर", "थ", "फां", "मोन",
    "गर", "स", "स\u02bc", "गा", "थाइ", "थाय", "फं", "दों", "गुर", "फेर",
}

# Inanimate predicate nouns (trigger बियो -> "this" in equational sentences like बियो बारसे समायना बिबार)
CURRENCY_NOUNS: Set[str] = {"रां", "थाखा"}
DITRANSITIVE_STEMS: Set[str] = {"हो", "हर", "खिन्था", "खोन्था", "खिनथा", "खोनथा", "दिन्थि", "बुं"}
PRONOMINAL_DATIVE_EN: Dict[str, str] = {
    "to me": "me",
    "to us": "us",
    "to you": "you",
    "to him/her": "him/her",
    "to him": "him",
    "to her": "her",
    "to them": "them",
}

# Verbs taking a Dative experiencer (-नो: आंनो, नोंनो, बिनो) as the English grammatical Subject
DATIVE_SUBJECT_VERBS: Set[str] = {"नां", "नांगौ", "नाङा", "नांगोन", "नांगौमोन"}
DATIVE_TO_NOM_PRON: Dict[str, str] = {
    "to me": "I",
    "to us": "we",
    "to you": "you",
    "to him/her": "he/she",
    "to him": "he",
    "to her": "she",
    "to them": "they",
}

# Verbs where aspectual suffix -बाव translates as "more" (rather than "again")
MORE_MODIFIER_VERBS: Set[str] = {"नां", "नांगौ", "नाङा", "जा", "लों", "हो", "हर", "ला", "बाय"}

# Agentive transitive verbs where a subjectless inanimate "what + Noun" WH-phrase is the patient (passive in English)
AGENTIVE_TRANSITIVE_VERBS: Set[str] = {
    "सं", "जा", "लों", "फराय", "लिर", "माव", "खालाम", "बानाय",
    "बाय", "फान", "दान", "सु", "नाय", "खोना", "ला", "हो",
}
ANIMATE_NOUNS: Set[str] = {
    "मानसि", "सुबुं", "गथ\u02bc", "फरायसा", "फोरोंगिरि", "बिमा", "बिफा",
    "आयै", "आफा", "आदा", "बिदा", "आब\u02bc", "आबै", "आबौ", "आगै", "बाबु",
    "बाजै", "फंबाय", "मोसौ", "दाउसिन", "दाव", "ना", "सैमा", "मावजि", "बोरमा", "अमा",
}


INANIMATE_NOUNS: Set[str] = {
    "बिबार", "बिजाब", "न\u02bc", "नव", "बिफां", "फिथाइ", "आपेल", "आफेल", "थालिर",
    "थाइजौ", "लामा", "दरजा", "खोलोम", "थाखा", "रां", "दै", "ओंखाम", "गांसो",
    "फोथार", "बाथ्रा", "मुवा", "बेसाद", "गारि", "मासि", "टेबोल", "बाकस",
    "गुदुं", "गब्लं", "गरं", "गामि", "फरायसालि", "दैमा", "हाजो",
    "सिफा", "गन्थं", "मोखां", "आखाइ", "आथिं", "मेगन", "खोमा",
}

# Context cues for domain-level homonym disambiguation of गरं ("hole" vs "gorge" vs "mountain pass")
GEOGRAPHY_CUES: Set[str] = {"हाजो", "दैमा", "जायगा", "हाग्रा", "हाग्रामा", "हायेन", "जौयेन", "हादान"}
PASS_ROUTE_CUES: Set[str] = {"लामा", "थां", "फै", "बार", "थाबाय", "खार"}

# High-frequency vowel-final Bodo verbs whose -य- glide forms (-यो / -या) collide with rarer -य-final verbs
# (e.g. था 'stay/live' + ओ -> थायो vs थाय 'bear fruit' + ओ -> थायो; ला 'take' vs लाय 'fetch'; हा 'can' vs हाय)
CORE_GLIDE_VERBS: Set[str] = {"था", "ला", "हा", "जा", "हो", "नु", "फै", "दा", "खा", "सा"}
FRUIT_PLANT_CUES: Set[str] = {"फिथाइ", "फिथाय", "बिफां", "थाइजौ", "थालिर", "खाथाल", "जोगोनार", "आपेल", "आफेल"}

# Built-in fallback POS-specific glosses for key adj./n. homonyms (works even before re-running clean_mt_lexicon.py)
HOMONYM_POS_FALLBACK: Dict[str, Dict[str, str]] = {
    "गुदुं": {"adj.": "hot", "n.": "hole"},
    "गब्लं": {"adj.": "hollow", "n.": "hole", "v.": "become hollow"},
}

# Mass / abstract / proper nouns that should NOT get automatic "the" on Nominative -आ
NO_THE_NOUNS: Set[str] = {
    "water", "rice", "cooked rice", "uncooked rice", "milk", "rain", "grass",
    "cattle", "money", "time", "knowledge", "truth", "victory", "peace",
    "health", "god", "english", "bodo", "bwisagu", "baisagu", "ram", "rama",
    "shyam", "ravana", "guwahati", "delhi", "grandmother", "grandfather",
    "mother", "father", "madam", "sir", "elder brother", "younger brother", "others",
}

# Nouns that are inherently plural/generic when unmarked or pluralized
EXISTING_DETERMINER_STARTS = (
    "the ", "a ", "an ", "this ", "that ", "these ", "those ",
    "my ", "your ", "his ", "her ", "his/her ", "our ", "their ", "its ",
    "one ", "two ", "three ", "four ", "five ", "six ", "seven ", "eight ", "nine ", "ten ",
    "every ", "some ", "any ", "no ", "all ", "many ", "much ", "whose ", "which ", "what ", "how ",
)

# English verbs requiring a preposition before a Bodo accusative (-खौ) direct object
EN_PREP_OBJECT_VERBS: Dict[str, str] = {
    "ने": "for",     # wait for [me]
    "नाय": "at",     # look at [him]
    "खोना": "to",    # listen to (when gloss is listen)
}

# English infinitive verbs taking a trailing preposition after predicate adjectives ("beautiful to look at")
EN_ADJ_INF_PREPS: Dict[str, str] = {
    "look": "at",
    "listen": "to",
    "sit": "on",
    "talk": "to",
    "play": "with",
}

# Polysemous high-frequency Bodo roots (for ambiguity reporting on isolated/underspecified inputs)
POLYSEMOUS_WORDS: Dict[str, List[str]] = {
    "जा": ["eat", "become", "happen"],
    "हा": ["can / be able", "rain (with अखा)", "cut / harvest"],
    "हो": ["give", "drive", "cause / let"],
    "था": ["stay", "live", "remain"],
    "ला": ["take", "bring"],
    "बियो": ["he/she", "this / it"],
    "गुदुं": ["hot", "hole", "opening"],
    "गरं": ["hole", "gorge", "mountain pass"],
    "थांखि": ["goal", "purpose", "plan", "decision"],
}

# Regex detecting Bihung metalinguistic / inflected-form glosses (e.g. "the present indefinite form of the verb जा")
METALINGUISTIC_GLOSS_RE = re.compile(
    r"\b("
    r"present\s+indefinite|present\s+continuous|present\s+perfect|"
    r"past\s+tense|past\s+indefinite|past\s+continuous|past\s+participle|"
    r"future\s+tense|imperative\s+form|infinitive\s+form|negative\s+form|"
    r"causative\s+form|passive\s+form|plural\s+form|verbal\s+noun|"
    r"form\s+of\s+the\s+verb|form\s+of\s+verb|inflected\s+form|used\s+in\s+loan\s+words?\s+only"
    r")\b",
    re.IGNORECASE,
)


def _is_metalinguistic_entry(entry: Optional[Dict[str, Any]]) -> bool:
    """Return True if a dictionary entry is a grammatical meta-description rather than a lexical gloss."""
    if not entry:
        return False
    raw_e = entry.get("e") or []
    first = str(raw_e[0]) if isinstance(raw_e, list) and raw_e else str(raw_e or "")
    return bool(METALINGUISTIC_GLOSS_RE.search(first))


def _indefinite_article_for(phrase: str) -> str:
    """Return 'an' before vowel sounds (honest, apple, hour, old), else 'a'."""
    w = phrase.strip().lower()
    if not w:
        return "a"
    if w.startswith(("honest", "hour", "heir", "honor", "honour")):
        return "an"
    if w.startswith(("uni", "use", "eur", "one ")):
        return "a"
    return "an" if w[0] in "aeiou" else "a"


def _add_definite_the(np_text: str, feat: Dict[str, Any], is_pronoun: bool) -> str:
    """Add English 'the' to singular Nominative-marked countable nouns lacking a determiner."""
    if is_pronoun or not np_text:
        return np_text
    low = np_text.strip().lower()
    if low.startswith(EXISTING_DETERMINER_STARTS):
        return np_text
    if low in NO_THE_NOUNS:
        return np_text
    if feat.get("plural") or feat.get("mood") == "nominalized":
        return np_text
    # Proper nouns (single or multi-word) and possessive proper NPs ("Anjay's book") do not take 'the'
    if feat.get("is_proper_noun"):
        return np_text
    if re.match(r"^[A-Z][^\s]*'s\s", np_text):
        return np_text
    if all(w[0].isupper() for w in np_text.split() if w):
        return np_text
    if low in _UNIQUE_THE_NOUNS or feat.get("case") == "NOM":
        return f"the {np_text}"
    return np_text


# Irregular English verbs: base -> (3sg, past, past_participle, gerund)
IRREGULAR_EN_VERBS: Dict[str, Tuple[str, str, str, str]] = {
    "be": ("is", "was", "been", "being"),
    "have": ("has", "had", "had", "having"),
    "do": ("does", "did", "done", "doing"),
    "go": ("goes", "went", "gone", "going"),
    "come": ("comes", "came", "come", "coming"),
    "eat": ("eats", "ate", "eaten", "eating"),
    "drink": ("drinks", "drank", "drunk", "drinking"),
    "read": ("reads", "read", "read", "reading"),
    "write": ("writes", "wrote", "written", "writing"),
    "give": ("gives", "gave", "given", "giving"),
    "take": ("takes", "took", "taken", "taking"),
    "see": ("sees", "saw", "seen", "seeing"),
    "hear": ("hears", "heard", "heard", "hearing"),
    "say": ("says", "said", "said", "saying"),
    "speak": ("speaks", "spoke", "spoken", "speaking"),
    "tell": ("tells", "told", "told", "telling"),
    "know": ("knows", "knew", "known", "knowing"),
    "think": ("thinks", "thought", "thought", "thinking"),
    "understand": ("understands", "understood", "understood", "understanding"),
    "teach": ("teaches", "taught", "taught", "teaching"),
    "learn": ("learns", "learned", "learned", "learning"),
    "sleep": ("sleeps", "slept", "slept", "sleeping"),
    "sit": ("sits", "sat", "sat", "sitting"),
    "stand": ("stands", "stood", "stood", "standing"),
    "run": ("runs", "ran", "run", "running"),
    "get": ("gets", "got", "gotten", "getting"),
    "make": ("makes", "made", "made", "making"),
    "bring": ("brings", "brought", "brought", "bringing"),
    "buy": ("buys", "bought", "bought", "buying"),
    "sell": ("sells", "sold", "sold", "selling"),
    "cut": ("cuts", "cut", "cut", "cutting"),
    "beat": ("beats", "beat", "beaten", "beating"),
    "break": ("breaks", "broke", "broken", "breaking"),
    "fall": ("falls", "fell", "fallen", "falling"),
    "fly": ("flies", "flew", "flown", "flying"),
    "sing": ("sings", "sang", "sung", "singing"),
    "swim": ("swims", "swam", "swum", "swimming"),
    "throw": ("throws", "threw", "thrown", "throwing"),
    "hold": ("holds", "held", "held", "holding"),
    "catch": ("catches", "caught", "caught", "catching"),
    "feel": ("feels", "felt", "felt", "feeling"),
    "find": ("finds", "found", "found", "finding"),
    "keep": ("keeps", "kept", "kept", "keeping"),
    "leave": ("leaves", "left", "left", "leaving"),
    "lose": ("loses", "lost", "lost", "losing"),
    "meet": ("meets", "met", "met", "meeting"),
    "pay": ("pays", "paid", "paid", "paying"),
    "put": ("puts", "put", "put", "putting"),
    "send": ("sends", "sent", "sent", "sending"),
    "show": ("shows", "showed", "shown", "showing"),
    "begin": ("begins", "began", "begun", "beginning"),
    "become": ("becomes", "became", "become", "becoming"),
    "grow": ("grows", "grew", "grown", "growing"),
    "wear": ("wears", "wore", "worn", "wearing"),
    "win": ("wins", "won", "won", "winning"),
    "die": ("dies", "died", "died", "dying"),
    "cry": ("cries", "cried", "cried", "crying"),
    "try": ("tries", "tried", "tried", "trying"),
    "carry": ("carries", "carried", "carried", "carrying"),
    "build": ("builds", "built", "built", "building"),
    "let": ("lets", "let", "let", "letting"),
    "feed": ("feeds", "fed", "fed", "feeding"),
    "rise": ("rises", "rose", "risen", "rising"),
}

CLASSIFIER_NOUN_HINTS: Dict[str, str] = {
    "सा": "", "मा": "", "गां": "", "गं": "", "थं": "", "थर": "", "दर": "",
    "खाव": "half", "थ": "", "फां": "", "मोन": "", "गर": "", "स": "",
    "दाब": "plot of", "गा": "", "थाइ": "", "फालो": "herd of", "हालि": "pair of",
    "मुथा": "handful of", "खेब": "time(s)", "फं": "", "दों": "", "बार": "",
    "जाब": "pile of", "गुर": "", "फेर": "", "खादा": "basketful of",
    "महन": "maund of", "खुरै": "bowlful of", "गारि": "cartload of",
}

CLAUSE_SPLITTERS: Set[str] = {
    "आरो", "नाथाय", "थेवबो", "एबा", "नङाब्ला", "नङब्ला",
    "दि", "मानोना", "बिनिखायनो", "बेनिखायनो", "जाहाथे", "अब्ला", "होमब्लासो",
}

TRAILING_Q_PARTICLES: Set[str] = {"नामा", "ना", "दा", "से", "दाबि"}
TRAILING_VOCATIVE_PARTICLES: Set[str] = {"लै", "ब्रा"}
QUOTATIVE_MARKERS: Set[str] = {"होननानै", "होनना"}

SENTENCE_END_RE = re.compile(r"(?<=[।?!])\s+|\n+")
PUNCT_STRIP_RE = re.compile(r"^([\"“”(\[\]]*)(.+?)([\"“”)\],;:।?!.]*)$")


# =====================================================================
# English Morphology Helpers
# =====================================================================

def _inflect_en_verb(base_phrase: str, form: str) -> str:
    """Inflect an English verb or short verb phrase (base, 3sg, past, pp, ing)."""
    cleaned = base_phrase.strip()
    if cleaned.lower().startswith("to "):
        cleaned = cleaned[3:].strip()
    if not cleaned:
        return ""
    parts = cleaned.split(" ", 1)
    v = parts[0].lower()
    rest = (" " + parts[1]) if len(parts) > 1 else ""

    if v in IRREGULAR_EN_VERBS:
        v_3sg, v_past, v_pp, v_ing = IRREGULAR_EN_VERBS[v]
        if form == "base":
            return v + rest
        if form == "3sg":
            return v_3sg + rest
        if form == "past":
            return v_past + rest
        if form == "pp":
            return v_pp + rest
        if form == "ing":
            return v_ing + rest
        return v + rest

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


def _pluralize_en_noun(noun: str) -> str:
    w = noun.strip()
    if not w:
        return w
    if " " in w:
        # Pluralize head noun of simple modifier+noun phrases (e.g. "mango tree" -> "mango trees"), skip prepositional phrases
        if any(p in f" {w.lower()} " for p in (" of ", " in ", " on ", " at ", " to ", " for ", " with ", " by ", " from ")):
            return w
        head_prefix, last_tok = w.rsplit(" ", 1)
        return f"{head_prefix} {_pluralize_en_noun(last_tok)}"
    low = w.lower()
    irreg = {
        "man": "men", "woman": "women", "child": "children", "person": "people",
        "foot": "feet", "tooth": "teeth", "mouse": "mice", "ox": "oxen",
        "fish": "fish", "sheep": "sheep", "deer": "deer", "cattle": "cattle",
        "rice": "rice", "water": "water", "grass": "grass", "milk": "milk",
        "money": "money", "time": "time", "others": "others",
    }
    if low in irreg:
        return irreg[low]
    if low.endswith(("s", "sh", "ch", "x", "z")):
        return w + "es"
    if len(low) > 2 and low.endswith("y") and low[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def _clean_primary_gloss(raw_e: Any, is_verb: bool = False) -> str:
    if isinstance(raw_e, list):
        first = str(raw_e[0]) if raw_e else ""
    else:
        first = str(raw_e or "")
    first = re.split(r"[;]", first)[0].strip()
    no_paren = re.sub(r"\s*\([^)]*\)", "", first).strip()
    if no_paren:
        first = no_paren
    first = first.split(",")[0].strip().rstrip(".")
    if is_verb and first.lower().startswith("to "):
        first = first[3:].strip()
    return first


# =====================================================================
# BodoDraftTranslator Engine (v3)
# =====================================================================

class BodoDraftTranslator:
    """Offline grammar-aware Bodo -> English draft translator using BihungSearchIndex."""

    def __init__(
        self,
        search_index: Any,
        g2p_module: Any,
        verified_corpus_path: Optional[Path] = None,
        default_gender: str = "male",
    ) -> None:
        self.index = search_index
        self.default_gender = default_gender
        self.g2p = g2p_module
        self.suffix_inv = search_index.suffix_inventory
        self.prefix_inv = getattr(search_index, "prefix_inventory", None)
        self.verified_tm: Dict[str, Dict[str, Any]] = {}
        if verified_corpus_path is not None:
            self.load_verified_corpus(verified_corpus_path)

        self.mwe_map: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        self.max_mwe_len: int = 1
        self._build_mwe_index()

        self.proper_nouns: Dict[str, str] = {}
        self.surnames: Dict[str, str] = {}
        self.places: Set[str] = set()
        self.female_names: Set[str] = set()
        self.male_names: Set[str] = set()
        self._load_proper_nouns()

        self.known_roots: Set[str] = set()
        for w_key, idxs_k in self.index.dev_exact.items():
            ent_k = self.index.entries[idxs_k[0]]
            gloss_k = str(ent_k.get("mt") or ent_k.get("gloss") or (ent_k.get("e") or [""])[0])
            if len(w_key) <= 2 and _ALPHABET_LETTER_RE.search(gloss_k):
                continue
            self.known_roots.add(w_key)
            # Register halant-nasal twin so एन्जरा decomposes cleanly to एन्जर -> एनजर
            v_hal = re.sub(r"([नमल])([जतदकगपब])", r"\1्\2", w_key)
            if v_hal != w_key:
                self.known_roots.add(v_hal)
            if len(w_key) >= 3 and w_key.endswith("इ") and w_key[-2] in "ाुूेोअआउएओ":
                self.known_roots.add(w_key[:-1] + "य")
        self.known_roots.update(self.proper_nouns.keys())
        self.known_roots.update(self.surnames.keys())
        for w in BUILTIN_PRONOUNS:
            self.known_roots.add(self.g2p.normalize_bodo(w))
        for w in BUILTIN_FUNCTION_WORDS:
            self.known_roots.add(self.g2p.normalize_bodo(w))
        for w in BUILTIN_NUMERALS:
            self.known_roots.add(self.g2p.normalize_bodo(w))
        for w in BUILTIN_WH_WORDS:
            self.known_roots.add(self.g2p.normalize_bodo(w))

    def _load_proper_nouns(self, path: Optional[Path] = None) -> int:
        candidates = [path] if path is not None else [
            Path.cwd() / "data" / "lexicon" / "proper_nouns.json",
            Path(__file__).resolve().parents[3] / "data" / "lexicon" / "proper_nouns.json",
        ]
        for cand in candidates:
            if cand is not None and cand.exists():
                raw = json.loads(cand.read_text(encoding="utf-8-sig"))
                mapping = raw.get("proper_nouns", raw) if isinstance(raw, dict) else {}
                for k, v in mapping.items():
                    if not str(k).startswith("_") and isinstance(v, str) and v.strip():
                        self.proper_nouns[self.g2p.normalize_bodo(k)] = v.strip()
                sur_map = raw.get("surnames", {}) if isinstance(raw, dict) else {}
                for k, v in sur_map.items():
                    if not str(k).startswith("_") and isinstance(v, str) and v.strip():
                        self.surnames[self.g2p.normalize_bodo(k)] = v.strip()
                for pl in (raw.get("places", []) if isinstance(raw, dict) else []):
                    if isinstance(pl, str) and pl.strip():
                        self.places.add(self.g2p.normalize_bodo(pl))
                for fn in (raw.get("female_names", []) if isinstance(raw, dict) else []):
                    if isinstance(fn, str) and fn.strip():
                        nf = self.g2p.normalize_bodo(fn)
                        self.female_names.add(nf)
                        self.proper_nouns.setdefault(nf, transliterate_proper_noun(nf, capitalize=True))
                for mn in (raw.get("male_names", []) if isinstance(raw, dict) else []):
                    if isinstance(mn, str) and mn.strip():
                        nm = self.g2p.normalize_bodo(mn)
                        self.male_names.add(nm)
                        self.proper_nouns.setdefault(nm, transliterate_proper_noun(nm, capitalize=True))
                return len(self.proper_nouns)
        return 0

    def _build_mwe_index(self) -> None:
        self.mwe_map.clear()
        self.mwe_tail_roots: Set[str] = set()
        self.max_mwe_len = 1
        for entry in self.index.entries:
            raw_w = str(entry.get("word", "")).strip()
            if " " not in raw_w or "/" in raw_w:
                continue
            toks = tuple(self.g2p.normalize_bodo(t) for t in raw_w.split() if t.strip())
            if 2 <= len(toks) <= 5 and toks not in self.mwe_map:
                self.mwe_map[toks] = entry
                self.mwe_tail_roots.add(toks[-1])
                if len(toks) > self.max_mwe_len:
                    self.max_mwe_len = len(toks)

    def load_verified_corpus(self, path: Path) -> int:
        """Load human-verified sentences from parallel_brx_en.jsonl for optional exact TM lookup."""
        self.verified_tm.clear()
        p = Path(path)
        if not p.exists():
            return 0
        with p.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                brx = str(rec.get("brx") or "").strip()
                en = str(rec.get("en") or "").strip()
                if brx and en:
                    key = self.g2p.normalize_bodo(brx).rstrip("।.?! ")
                    self.verified_tm[key] = {
                        "id": rec.get("id", ""),
                        "brx": brx,
                        "en": en,
                        "quality": rec.get("quality", ""),
                        "source": (rec.get("source") or {}).get("book", ""),
                    }
        return len(self.verified_tm)

    def _lookup_entry(self, norm_word: str) -> Optional[Dict[str, Any]]:
        idxs = self.index.dev_exact.get(norm_word)
        if idxs:
            return self.index.entries[idxs[0]]
        if norm_word and norm_word[-1] in self.g2p.CONSONANTS_IPA:
            idxs2 = self.index.dev_exact.get(norm_word + "\u02bc")
            if idxs2:
                return self.index.entries[idxs2[0]]
        for alt_w in _bodo_orth_variants(norm_word):
            idxs_alt = self.index.dev_exact.get(alt_w)
            if idxs_alt:
                return self.index.entries[idxs_alt[0]]
        return None

    def _entry_pos_list(self, entry: Optional[Dict[str, Any]], norm_word: str) -> List[str]:
        if norm_word in BUILTIN_WH_WORDS:
            return ["wh."]
        if norm_word in BUILTIN_PRONOUNS:
            return ["pron."]
        if norm_word in BUILTIN_NUMERALS:
            return ["num."]
        if norm_word in self.proper_nouns:
            return ["n."]
        if entry is not None:
            raw_pos = entry.get("pos", entry.get("p", []))
            if isinstance(raw_pos, list) and raw_pos:
                return [str(p).strip() for p in raw_pos if str(p).strip()]
            if isinstance(raw_pos, str) and raw_pos.strip():
                return [raw_pos.strip()]
        if norm_word in BUILTIN_FUNCTION_WORDS:
            return [BUILTIN_FUNCTION_WORDS[norm_word][0]]
        return []

    def _entry_gloss(
        self,
        entry: Optional[Dict[str, Any]],
        norm_word: str,
        is_verb: bool = False,
        prefer_pos: Optional[str] = None,
    ) -> str:
        if norm_word in BUILTIN_WH_WORDS:
            return BUILTIN_WH_WORDS[norm_word][0]
        if norm_word in BUILTIN_PRONOUNS:
            return BUILTIN_PRONOUNS[norm_word]["nom"]
        if norm_word in BUILTIN_NUMERALS:
            return BUILTIN_NUMERALS[norm_word]
        if norm_word in self.proper_nouns:
            return self.proper_nouns[norm_word]
        if norm_word in BUILTIN_FUNCTION_WORDS:
            pos_b, gloss_b = BUILTIN_FUNCTION_WORDS[norm_word]
            if pos_b in ("conj.", "postp.", "part.", "v.aux.", "det.", "interj.", "adv.") and (prefer_pos is None or prefer_pos == pos_b):
                return gloss_b
        # Direct POS-aware sense lookup for polysemous entries (e.g., गुदुं adj.=hot vs n.=hole; गब्लं adj.=hollow vs n.=hole)
        if entry is not None:
            senses = entry.get("senses")
            if isinstance(senses, list) and senses:
                if prefer_pos:
                    pref_p = prefer_pos.lower().rstrip(".")
                    for sn in senses:
                        sp = str(sn.get("pos", "")).lower().rstrip(".")
                        if (sp == pref_p or (pref_p == "adj" and sp.startswith("adj")) or (pref_p == "v" and sp.startswith("v"))) and sn.get("gloss"):
                            return str(sn["gloss"]).strip()
                if is_verb:
                    for sn in senses:
                        if str(sn.get("pos", "")).startswith("v") and sn.get("gloss"):
                            return str(sn["gloss"]).strip()
                else:
                    for sn in senses:
                        if not str(sn.get("pos", "")).startswith("v") and sn.get("gloss"):
                            return str(sn["gloss"]).strip()
            if prefer_pos and norm_word in HOMONYM_POS_FALLBACK:
                fb = HOMONYM_POS_FALLBACK[norm_word].get(prefer_pos)
                if fb:
                    return fb
            # 2) Prefer cleaned "mt" concise gloss
            mt_g = str(entry.get("mt") or "").strip()
            if mt_g:
                return mt_g[3:].strip() if (is_verb and mt_g.lower().startswith("to ")) else mt_g
            # 3) Fallback to raw dictionary "e"
            if entry.get("e"):
                g = _clean_primary_gloss(entry["e"], is_verb=is_verb)
                if g:
                    return g
        if prefer_pos and norm_word in HOMONYM_POS_FALLBACK:
            fb = HOMONYM_POS_FALLBACK[norm_word].get(prefer_pos)
            if fb:
                return fb
        if norm_word in BUILTIN_FUNCTION_WORDS:
            return BUILTIN_FUNCTION_WORDS[norm_word][1]
        return ""

    def _entry_has_pos_sense(self, entry: Optional[Dict[str, Any]], norm_word: str, target_pos: str) -> bool:
        """Return True if entry (or homonym fallback) has a sense matching target_pos ('n.', 'adj.', 'v.')."""
        tp = target_pos.lower().rstrip(".")
        if norm_word in HOMONYM_POS_FALLBACK and target_pos in HOMONYM_POS_FALLBACK[norm_word]:
            return True
        if entry is None:
            return False
        senses = entry.get("senses")
        if isinstance(senses, list):
            for sn in senses:
                sp = str(sn.get("pos", "")).lower().rstrip(".")
                if (sp == tp or (tp == "adj" and sp.startswith("adj"))) and sn.get("gloss"):
                    return True
        raw_pos = entry.get("pos", entry.get("p", []))
        if isinstance(raw_pos, str):
            raw_pos = [raw_pos]
        for p in raw_pos:
            sp = str(p).lower().rstrip(".")
            if sp == tp or (tp == "adj" and sp.startswith("adj")):
                return True
        return False

    def _decode_affixes(
        self,
        stem: str,
        stem_pos: List[str],
        stem_gloss: str,
        prefixes: List[Dict[str, Any]],
        suffixes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Convert prefix + stem + suffix chain into structured grammatical features."""
        features: Dict[str, Any] = {
            "role": "other",
            "case": None,
            "plural": False,
            "tense": None,
            "aspect": None,
            "mood": None,
            "voice": "active",
            "neg": None,
            "causative": False,
            "attached_q": False,
            "wh_kind": None,
            "focus": [],
            "modifiers": [],
            "classifier": None,
            "tags": [],
            "phenomena": [],
        }

        if stem in BUILTIN_WH_WORDS and not suffixes:
            features["role"] = "wh"
            features["wh_kind"] = BUILTIN_WH_WORDS[stem][1]
            features["tags"].append("WH")
            features["phenomena"].append("wh_question")
            return features

        suf_names = [s.get("suffix", "") for s in suffixes]

        verbal_sufs = {
            "दों", "दोंमोन", "बाय", "बायमोन", "नायसै", "गोन", "गौमोन", "गौ", "सै", "साय",
            "आखै", "आखैमोन", "आखिसै", "आमोन", "आसै", "लिया", "गासिनो", "जा",
            "थों", "थोंसै", "दो", "द\u02bc", "द", "थ\u02bc", "थ", "नानै", "नाय",
            "ग्रा", "गिरि", "थाव", "नांगौ", "नांगौमोन", "नांगोन", "हागौ", "हागौमोन",
            "सान्दि", "जासे", "आसिम", "खो", "खां", "जोब", "फिन", "बाव", "हर",
            "लां", "ग्रो", "खोमा", "फ्लां", "हो", "लाय", "ज्लाय", "बा", "ब्ला", "ब्लाबो",
            "मोनब्ला", "ओइ", "ओइनो", "फेरै",
        }
        strict_nominal_sufs = {"आव", "नियाव", "निफ्राय", "नि", "हा", "खौ", "जों", "सिम", "फोर", "सोर", "ख्रुइ"}
        has_strict_nominal = any(sn in strict_nominal_sufs for sn in suf_names)
        has_verbal_suf = any(sn in verbal_sufs for sn in suf_names)
        has_noun_pos = any(p in ("n.", "pron.", "num.", "adj.") for p in stem_pos)

        has_verbal_pref = any(p.get("category") in ("negative_imperative", "causative") for p in prefixes)
        primary_is_verb = bool(stem_pos) and stem_pos[0].startswith("v")
        has_pres_o_verb = ("ओ" in suf_names) and (stem not in BUILTIN_PRONOUNS) and any(p.startswith("v") for p in stem_pos)
        is_verb = (
            primary_is_verb
            or (any(p.startswith("v") for p in stem_pos) and not has_noun_pos)
            or has_verbal_pref
            or has_verbal_suf
            or has_pres_o_verb
        )
        # Homonym disambiguation (e.g. हर n./v., बार n./v., सान n./v.):
        # strict nominal case suffix (-आव, -नि, -खौ, -जों, -निफ्राय, -फोर) without verbal suffix -> NOUN!
        if has_strict_nominal and not has_verbal_suf and has_noun_pos:
            is_verb = False
        if stem in BUILTIN_PRONOUNS:
            is_verb = False
        # Concessive -ब्लाबो on adjectives/nouns (e.g. गोरिबब्लाबो = although poor)
        is_adj_concessive = (not any(p.startswith("v") for p in stem_pos)) and ("ब्लाबो" in suf_names)
        if is_adj_concessive:
            is_verb = False

        # Nominalized forms (-नाय, -ग्रा, -गिरि) — EXCEPT -नाय + खाय (reason clause)
        is_reason_clause = ("नाय" in suf_names and "खाय" in suf_names)
        is_narr_past_seq = ("नाय" in suf_names and "सै" in suf_names) or ("नायसै" in suf_names)
        is_nominalized = any(sn in ("नाय", "ग्रा", "गिरि") for sn in suf_names) and not is_reason_clause and not is_narr_past_seq
        is_classifier_num = any(p.get("category") == "numeral_definitive" for p in prefixes) and stem in BUILTIN_NUMERALS

        # --- Process Prefixes ---
        for p in prefixes:
            cat = p.get("category", "")
            pname = p.get("prefix", "")
            if cat == "negative_imperative":
                features["mood"] = "imperative"
                features["neg"] = "neg_imp"
                features["tags"].append("NEG.IMP")
                features["phenomena"].append("negative_imperative")
            elif cat == "negative":
                features["neg"] = "privative"
                features["tags"].append("NEG")
                features["phenomena"].append("negative_prefix")
            elif cat == "numeral_definitive":
                features["classifier"] = pname
                features["tags"].append(f"CLF:{pname}")
                features["phenomena"].append("numeral_definitive")
            elif cat == "causative":
                features["causative"] = True
                features["tags"].append("CAUS")
                features["phenomena"].append("causative")

        # --- Process Suffixes ---
        for idx, s in enumerate(suffixes):
            sn = s.get("suffix", "")
            sf = s.get("surface", "")
            is_last_suf = (idx == len(suffixes) - 1)

            # Attached interrogative clitics (-ना / -दा) at the very end of a verb
            if is_verb and is_last_suf and sn in ("ना", "दा") and idx > 0:
                features["attached_q"] = True
                features["tags"].append("Q")
                features["phenomena"].append("yes_no_question")
                continue

            # Reason clause -नाय + खाय (-नायखाय -> because ...)
            if is_reason_clause and sn == "नाय":
                continue
            if is_reason_clause and sn == "खाय":
                features["mood"] = "because_clause"
                features["tags"].append("BECAUSE")
                features["phenomena"].append("reason_clause")
                continue

            # Concessive on adjectives (गोरिबब्लाबो -> although poor)
            if is_adj_concessive and sn == "ब्लाबो":
                features["mood"] = "although_adj"
                features["tags"].append("ALTHOUGH")
                features["phenomena"].append("concessive_clause")
                continue

            if sn in ("फोर", "सोर", "मोन") and (not is_verb or is_nominalized or stem in BUILTIN_PRONOUNS):
                if sn == "मोन" and idx > 0 and suf_names[idx - 1] in ("दों", "गौ", "आ", "ओ", "बाय"):
                    if suf_names[idx - 1] == "ओ":
                        features["tense"] = "past"
                        features["aspect"] = "habit"
                        features["tags"].append("USED.TO")
                        features["phenomena"].append("past_habit")
                    else:
                        features["tense"] = "past"
                        features["tags"].append("PAST")
                elif sn == "मोन" and is_verb and not is_nominalized:
                    features["tense"] = "past"
                    features["tags"].append("PAST")
                else:
                    features["plural"] = True
                    features["tags"].append("PL")
                    features["phenomena"].append("plural")
                    if sf == "फ्रा":
                        features["case"] = "NOM"
                        features["tags"].append("NOM")
                continue

            if sn == "थां" and stem in BUILTIN_PRONOUNS:
                features["tags"].append("HON")
                features["phenomena"].append("honorific")
                continue

            # Nominal cases
            if not is_verb or is_nominalized or is_classifier_num:
                if sn == "आ" or (sn == "ओ" and stem in BUILTIN_PRONOUNS):
                    features["case"] = "NOM"
                    features["tags"].append("NOM")
                    continue
                if sn == "खौ":
                    features["case"] = "ACC"
                    features["tags"].append("ACC")
                    features["phenomena"].append("accusative")
                    continue
                if sn == "जों":
                    features["case"] = "INS"
                    features["tags"].append("INS")
                    features["phenomena"].append("instrumental")
                    continue
                if sn == "नो":
                    if features["case"] is not None:
                        features["focus"].append("emphatic")
                        features["tags"].append("EMPH")
                        features["phenomena"].append("emphatic_enclitic")
                    elif stem in ("बे", "बै"):
                        features["case"] = "NOM"
                        features["focus"].append("emphatic")
                        features["tags"].append("EMPH")
                        features["phenomena"].append("emphatic_demonstrative")
                    else:
                        features["case"] = "DAT"
                        features["tags"].append("DAT")
                        features["phenomena"].append("dative")
                    continue
                if sn == "निफ्राय":
                    features["case"] = "ABL"
                    features["tags"].append("ABL")
                    features["phenomena"].append("ablative")
                    continue
                if sn == "हा" and stem in _DIRECTION_NOUNS:
                    features["case"] = "LOC"
                    features["tags"].append("LOC")
                    features["phenomena"].append("locative_direction")
                    continue
                if sn in ("नि", "हा"):
                    features["case"] = "GEN"
                    features["tags"].append("GEN")
                    features["phenomena"].append("genitive")
                    continue
                if sn in ("आव", "नियाव"):
                    features["case"] = "LOC"
                    features["tags"].append("LOC")
                    features["phenomena"].append("locative")
                    continue
                if sn == "सिम":
                    features["case"] = "ALL"
                    features["tags"].append("UPTO")
                    continue
                if sn == "ख्रुइ":
                    features["case"] = "COMP"
                    features["tags"].append("THAN")
                    features["phenomena"].append("comparative")
                    continue
                if sn == "फ्रोम":
                    features["focus"].append("every")
                    features["tags"].append("DIST")
                    continue

            # Shared clitics
            if sn == "लै":
                features["tags"].append("VOC")
                features["phenomena"].append("colloquial_vocative")
                if not is_verb:
                    features["case"] = "VOC"
                continue
            if sn == "बो":
                features["focus"].append("also")
                features["tags"].append("ALSO")
                continue
            if sn in ("ल", "ल\u02bc"):
                features["focus"].append("only")
                features["tags"].append("ONLY")
                continue
            if sn == "सो":
                features["focus"].append("focus")
                features["tags"].append("FOC")
                continue
            if sn == "खाय":
                features["case"] = "CAUSE"
                features["tags"].append("BECAUSE")
                continue

            # Verbal voice, causative, tense, aspect, mood, negation
            if sn == "जा":
                features["voice"] = "passive"
                features["tags"].append("PASS")
                features["phenomena"].append("passive_voice")
            elif sn == "हो":
                features["causative"] = True
                features["tags"].append("CAUS")
                features["phenomena"].append("causative")
            elif sn == "दों":
                features["tense"] = "present"
                features["aspect"] = "prog"
                features["tags"].append("PRES.PROG")
                features["phenomena"].append("present_progressive")
            elif sn == "गासिनो":
                features["aspect"] = "prog"
                features["tags"].append("CONT")
                features["phenomena"].append("continuous_aspect")
            elif sn == "दोंमोन":
                features["tense"] = "past"
                features["aspect"] = "prog"
                features["tags"].append("PAST.CONT")
                features["phenomena"].append("past_continuous")
            elif sn == "बायमोन":
                features["tense"] = "past"
                features["aspect"] = "perf"
                features["tags"].append("PAST.PERF")
                features["phenomena"].append("past_perfect")
            elif sn == "मोन":
                if features["tense"] == "present" and features["aspect"] == "indef":
                    features["tense"] = "past"
                    features["aspect"] = "habit"
                    features["tags"].append("USED.TO")
                    features["phenomena"].append("past_habit")
                else:
                    features["tense"] = "past"
                    features["tags"].append("PAST")
                    features["phenomena"].append("past_tense")
            elif sn == "बाय":
                features["tense"] = "present"
                features["aspect"] = "perf"
                features["tags"].append("PERF")
                features["phenomena"].append("perfect_aspect")
            elif sn == "गोन":
                features["tense"] = "future"
                if "already" in features["modifiers"] or "खा" in suf_names:
                    features["aspect"] = "perf"
                    features["tags"].append("FUT.PERF")
                    features["phenomena"].append("future_perfect")
                else:
                    features["tags"].append("FUT")
                    features["phenomena"].append("future_tense")
            elif sn == "गौमोन":
                features["tense"] = "past"
                features["mood"] = "conditional"
                features["tags"].append("WOULD")
                features["phenomena"].append("preterite_conditional")
            elif sn == "गौ":
                features["mood"] = "desiderative"
                features["tags"].append("MOD.DESID")
            elif sn == "हागौ":
                features["mood"] = "possibility"
                features["tags"].append("MAY")
                features["phenomena"].append("modal_possibility")
            elif sn == "हागौमोन":
                features["tense"] = "past"
                features["mood"] = "possibility_past"
                features["tags"].append("COULD.HAVE")
                features["phenomena"].append("modal_possibility")
            elif sn == "ओ":
                features["tense"] = "present"
                features["aspect"] = features["aspect"] or "indef"
                features["tags"].append("PRES")
            elif sn == "आ":
                features["neg"] = "neg_pres"
                features["tags"].append("NEG")
                features["phenomena"].append("verbal_negation")
            elif sn == "आखै":
                features["neg"] = "neg_perf"
                features["tags"].append("NEG.PERF")
                features["phenomena"].append("definite_negative")
            elif sn == "आखैमोन":
                features["neg"] = "neg_past_perf"
                features["tense"] = "past"
                features["tags"].append("NEG.PAST")
                features["phenomena"].append("negative_past")
            elif sn == "आखिसै":
                features["neg"] = "neg_emph"
                features["tags"].append("NEG.EMPH")
                features["phenomena"].append("definite_negative")
            elif sn == "आमोन" or sn == "आसै":
                features["neg"] = "neg_past"
                features["tense"] = "past"
                features["tags"].append("NEG.PAST")
                features["phenomena"].append("negative_past")
            elif sn == "लिया":
                features["neg"] = "neg_cess"
                features["tags"].append("NEG.NO_LONGER")
                features["phenomena"].append("cessation_negative")
            elif sn == "नांगौ":
                features["mood"] = "obligative"
                features["tags"].append("SHOULD")
                features["phenomena"].append("modal_obligation")
            elif sn == "नांगौमोन":
                features["tense"] = "past"
                features["mood"] = "obligative_past"
                features["tags"].append("SHOULD.HAVE")
                features["phenomena"].append("modal_obligation")
            elif sn == "नांगोन":
                features["mood"] = "obligative_fut"
                features["tense"] = "future"
                features["tags"].append("MUST.FUT")
                features["phenomena"].append("modal_obligation")
            elif sn in ("थों", "थोंसै"):
                features["mood"] = "optative"
                features["tags"].append("OPT")
                features["phenomena"].append("optative_mood")
            elif sn in ("दो", "द\u02bc", "द", "थ\u02bc", "साय"):
                features["mood"] = "imperative"
                features["tags"].append("IMP")
                features["phenomena"].append("imperative_mood")
            elif sn == "नि" and is_verb:
                features["mood"] = "hortative"
                features["tags"].append("HORT.1P")
            elif sn == "नो" and is_verb:
                features["mood"] = "infinitive"
                features["tags"].append("INF")
                features["phenomena"].append("infinitive")
            elif sn == "नायसै":
                features["tense"] = "past"
                features["tags"].append("NARR.PAST")
                features["phenomena"].append("narrative_past")
            elif sn == "सै":
                if is_narr_past_seq:
                    features["tense"] = "past"
                    features["mood"] = None
                    features["tags"].append("NARR.PAST")
                    features["phenomena"].append("narrative_past")
                else:
                    features["mood"] = "imminent"
                    features["tags"].append("ABOUT.TO")
            elif sn == "नानै":
                features["mood"] = "conj_part"
                features["tags"].append("CVB")
                features["phenomena"].append("nonfinite_clause")
            elif sn == "नाय":
                features["mood"] = "nominalized"
                features["tags"].append("NMLZ")
            elif sn in ("ग्रा", "गिरि"):
                features["mood"] = "agentive"
                features["tags"].append("AGT")
            elif sn == "थाव":
                features["mood"] = "worthy"
                features["tags"].append("WORTH")
            elif sn == "ब्लाबो":
                features["mood"] = "although"
                features["tags"].append("ALTHOUGH")
                features["phenomena"].append("concessive_clause")
            elif sn == "मोनब्ला":
                features["mood"] = "if_past_perf"
                features["tense"] = "past"
                features["tags"].append("IF.HAD")
                features["phenomena"].append("conditional_type3")
            elif sn in ("बा", "ब्ला"):
                features["mood"] = "if_cond"
                features["tags"].append("IF")
                features["phenomena"].append("conditional_clause")
            elif sn == "सान्दि":
                features["mood"] = "as_long_as"
                features["tags"].append("AS_LONG_AS")
                features["phenomena"].append("temporal_clause")
            elif sn in ("जासे", "आसिम"):
                features["mood"] = "until"
                features["tags"].append("UNTIL")
                features["phenomena"].append("extent_clause")
            elif sn == "खो":
                features["tense"] = "past"
                features["mood"] = "interrogative"
                features["tags"].append("PAST.Q")
                features["phenomena"].append("past_interrogative")
            elif sn == "ओइ":
                features["neg"] = "neg_nonfin"
                features["tags"].append("NEG.PTCP")
            elif sn in ("खां", "खा"):
                features["modifiers"].append("already")
                features["tags"].append("COMPL")
            elif sn == "जोब":
                features["modifiers"].append("completely")
                features["tags"].append("ALL")
            elif sn == "फिन":
                features["modifiers"].append("again")
                features["tags"].append("AGAIN")
            elif sn == "बाव":
                if stem in MORE_MODIFIER_VERBS:
                    features["modifiers"].append("more")
                    features["tags"].append("MORE")
                else:
                    features["modifiers"].append("again")
                    features["tags"].append("AGAIN")
            elif sn == "थार":
                features["modifiers"].append("definitely")
                features["tags"].append("EMPH")
            elif sn == "ग्रो":
                features["modifiers"].append("first")
                features["tags"].append("FIRST")
            elif sn == "खोमा":
                features["modifiers"].append("secretly")
                features["tags"].append("SECRET")
            elif sn == "फ्लां":
                features["modifiers"].append("accidentally")
                features["tags"].append("MISTAKENLY")
                features["phenomena"].append("accidental_aspect")
            elif sn in ("लाय", "ज्लाय"):
                features["modifiers"].append("mutually")
                features["tags"].append("RECIP")
            elif sn == "फेरै":
                features["neg"] = "never_before"
                features["tags"].append("NEVER.BEFORE")

        # Assign syntactic role
        if is_classifier_num:
            features["role"] = "quantifier"
        elif is_adj_concessive:
            features["role"] = "concessive_adj"
        elif is_verb and not is_nominalized:
            if features["mood"] in ("conj_part", "if_cond", "if_past_perf", "although", "as_long_as", "until", "because_clause"):
                features["role"] = "clause_verb"
            elif features["mood"] == "infinitive":
                features["role"] = "infinitive_verb"
            elif features["mood"] == "worthy":
                features["role"] = "adj"
            else:
                features["role"] = "verb"
        elif is_nominalized:
         if features["case"] == "ACC":
             features["role"] = "object"
         elif features["case"] == "NOM":
             features["role"] = "subject"
         elif features["case"] == "GEN":
             features["role"] = "possessive"
         elif features["case"] in ("LOC", "INS", "DAT", "ABL", "ALL", "COMP", "CAUSE"):
             features["role"] = "oblique"
         else:
             features["role"] = "noun"
        elif stem in BUILTIN_PRONOUNS:
            if features["case"] == "ACC":
                features["role"] = "object"
            elif features["case"] == "GEN":
                features["role"] = "possessive"
            elif features["case"] in ("LOC", "INS", "DAT", "ABL", "ALL", "COMP"):
                features["role"] = "oblique"
            else:
                features["role"] = "subject"
        elif any(p in ("conj.", "postp.", "part.", "interj.") for p in stem_pos) and features["case"] is None and not features["plural"]:
            features["role"] = stem_pos[0].rstrip(".")
        elif any(p.startswith("adv") for p in stem_pos):
            features["role"] = "adv"
        elif any(p.startswith("adj") or p == "det." for p in stem_pos) and features["case"] is None and not features["plural"]:
            features["role"] = "adj"
        else:
            if features["case"] == "VOC":
                features["role"] = "vocative"
            elif features["case"] == "ACC":
                features["role"] = "object"
            elif features["case"] == "NOM":
                features["role"] = "subject"
            elif features["case"] == "GEN":
                features["role"] = "possessive"
            elif features["case"] in ("LOC", "INS", "DAT", "ABL", "ALL", "COMP", "CAUSE"):
                features["role"] = "oblique"
            else:
                features["role"] = "noun"

        if stem == "नाङा" and features["neg"] is None:
            features["neg"] = "neg_pres"
            features["tense"] = features["tense"] or "present"
            if "NEG" not in features["tags"]:
                features["tags"].append("NEG")
        elif stem in ("नांगौ", "नां") and features["tense"] is None and features["mood"] in (None, "desiderative"):
            features["tense"] = "present"

        return features

    def _render_nominal_en(self, stem: str, stem_gloss: str, feat: Dict[str, Any]) -> str:
        if feat.get("classifier") and stem in BUILTIN_NUMERALS:
            num_en = BUILTIN_NUMERALS[stem]
            clf = feat["classifier"]
            hint = CLASSIFIER_NOUN_HINTS.get(clf, "")
            if clf == "खेब":
                phrase = f"{num_en} time" if num_en == "one" else f"{num_en} times"
            elif hint:
                phrase = f"{num_en} {hint}"
            else:
                phrase = num_en
            return self._wrap_case_prep(phrase, feat.get("case"), feat.get("focus", []))

        if stem in BUILTIN_PRONOUNS:
            pinfo = BUILTIN_PRONOUNS[stem]
            if feat["plural"] and stem == "बि":
                pinfo = BUILTIN_PRONOUNS["बिसोर"]
            elif feat["plural"] and stem == "नों":
                pinfo = BUILTIN_PRONOUNS["नोंसोर"]

            case = feat.get("case")
            if case == "GEN":
                base = pinfo["gen"]
            elif case in ("ACC", "DAT", "INS", "ABL", "LOC", "ALL", "COMP"):
                base = pinfo["obj"]
            else:
                base = pinfo["nom"]

            if case == "GEN":
                return self._apply_focus(base, feat.get("focus", []))
            return self._wrap_case_prep(base, case, feat.get("focus", []))

        base = stem_gloss or stem
        if feat.get("mood") == "nominalized":
            if base.lower() in ("happy", "good", "bad", "beautiful", "peaceful", "sad", "big", "small"):
                base = f"being {base}"
            else:
                base = _inflect_en_verb(base, "ing")
        elif feat.get("mood") == "agentive":
            base = f"one who {_inflect_en_verb(base, '3sg')}"
        elif feat.get("neg") == "privative":
            base = f"non-{base}"

        if feat["plural"]:
            base = _pluralize_en_noun(base)
        if "every" in feat.get("focus", []):
            base = f"every {base}"

        return self._wrap_case_prep(base, feat.get("case"), feat.get("focus", []))

    @staticmethod
    def _apply_focus(phrase: str, focus: List[str]) -> str:
        if "only" in focus:
            phrase = f"only {phrase}"
        if "also" in focus:
            phrase = f"{phrase} also"
        return phrase

    def _wrap_case_prep(self, phrase: str, case: Optional[str], focus: List[str]) -> str:
        if case in ("LOC", "ABL", "ALL") and phrase.strip().lower() in _UNIQUE_THE_NOUNS:
            phrase = f"the {phrase}"
        if case in ("INS", "LOC", "DAT", "ABL", "ALL") and phrase.strip().lower() == "wrong number":
            phrase = f"a {phrase}"
        if case == "INS":
            out = f"with {phrase}"
        elif case == "DAT":
            out = f"to {phrase}"
        elif case == "ABL":
            out = f"from {phrase}"
        elif case == "LOC":
            out = f"in {phrase}"
        elif case == "ALL":
            out = f"up to {phrase}"
        elif case == "GEN":
            out = f"{phrase}'s" if " " not in phrase else f"of {phrase}"
        elif case == "COMP":
            out = f"than {phrase}"
        elif case == "CAUSE":
            out = f"because of {phrase}"
        else:
            out = phrase
        return self._apply_focus(out, focus)

    def _render_verb_en(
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
        """Render verb as (auxiliary_or_None, rest_of_verb_phrase) so questions can invert cleanly!"""
        v = (stem_gloss or stem).strip()
        if v.lower().startswith("to "):
            v = v[3:].strip()

        be_pres = "am" if (subj_person == 1 and subj_num == "sg") else ("are" if (subj_num == "pl" or subj_person == 2) else "is")
        be_past = "were" if (subj_num == "pl" or subj_person == 2) else "was"
        have_pres = "has" if (subj_person == 3 and subj_num == "sg") else "have"
        do_pres = "does" if (subj_person == 3 and subj_num == "sg") else "do"

        # Existential / Copula stems
        if stem in ("दं", "दङ", "दों") and feat.get("role") == "verb":
            if feat.get("tense") == "past":
                return (be_past, "")
            return (be_pres, "")
        if stem == "दंमोन":
            return (be_past, "")
        if stem in ("गैया", "गै"):
            if feat.get("neg") == "neg_cess":
                return (be_pres, "no longer available")
            return (be_pres, "not")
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

        # Special causative lexical mappings (-हो)
        if causative and not passive:
            if stem == "जा":
                v = "feed"
                causative = False
            elif stem == "नु":
                v = "show"
                causative = False
            else:
                obj_part = f" {caus_obj}" if caus_obj else ""
                inner_v = _inflect_en_verb(v, "base")
                if stem in ("थां", "हाब", "फै"):
                    v = f"let{obj_part} {inner_v}"
                else:
                    v = f"make{obj_part} {inner_v}"

        aux: Optional[str] = None
        rest: str = ""

        # Handle non-finite / modal / negation / tense matrix
        if neg == "neg_imp":
            aux, rest = "do", f"not {_inflect_en_verb(v, 'base')}"
        elif mood == "infinitive":
            aux, rest = None, f"to {_inflect_en_verb(v, 'base')}"
        elif mood == "gerund":
            aux, rest = None, _inflect_en_verb(v, "ing")
        elif mood == "prospective_q":
            aux, rest = "will", _inflect_en_verb(v, "base")
        elif mood == "conj_part":
            aux, rest = None, _inflect_en_verb(v, "ing")
        elif mood == "worthy":
            aux, rest = None, f"worth {_inflect_en_verb(v, 'ing')}"
        elif mood == "if_past_perf":
            aux, rest = "had", _inflect_en_verb(v, "pp")
        elif mood == "if_cond":
            if neg:
                aux, rest = do_pres, f"not {_inflect_en_verb(v, 'base')}"
            elif cond_style == "type2":
                if v == "be" or stem == "जा":
                    aux, rest = None, "were"
                else:
                    aux, rest = None, _inflect_en_verb(v, "past")
            else:
                aux, rest = None, _inflect_en_verb(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
        elif mood == "although":
            if tense == "past":
                if neg:
                    aux, rest = "did", f"not {_inflect_en_verb(v, 'base')}"
                else:
                    aux, rest = None, _inflect_en_verb(v, "past")
            elif neg:
                aux, rest = do_pres, f"not {_inflect_en_verb(v, 'base')}"
            else:
                aux, rest = None, _inflect_en_verb(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
        elif mood == "until":
            # Bodo फैयासिम carries -आ but English "until" NEVER takes "not"!
            aux, rest = None, _inflect_en_verb(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
        elif mood == "as_long_as":
            aux, rest = None, _inflect_en_verb(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
        elif mood == "because_clause":
            aux, rest = None, _inflect_en_verb(v, "past")
        elif mood == "imperative":
            aux, rest = None, _inflect_en_verb(v, "base")
        elif mood == "optative":
            aux, rest = "may", _inflect_en_verb(v, "base")
        elif mood == "hortative":
            aux, rest = None, f"let {('us' if subj_num == 'pl' else 'me')} {_inflect_en_verb(v, 'base')}"
        elif mood == "can":
            aux, rest = "can", _inflect_en_verb(v, "base")
        elif mood == "cannot":
            aux, rest = "cannot", _inflect_en_verb(v, "base")
        elif mood == "could":
            aux, rest = "could", _inflect_en_verb(v, "base")
        elif mood == "could_have":
            aux, rest = "could", f"have {_inflect_en_verb(v, 'pp')}"
        elif mood == "possibility":
            aux, rest = "may", f"be {_inflect_en_verb(v, 'pp')}" if passive else _inflect_en_verb(v, "base")
        elif mood == "possibility_past":
            aux, rest = "could", f"have {_inflect_en_verb(v, 'pp')}"
        elif mood == "obligative":
            aux, rest = "should", f"be {_inflect_en_verb(v, 'pp')}" if passive else _inflect_en_verb(v, "base")
        elif mood == "obligative_neg":
            aux, rest = "should", f"not {_inflect_en_verb(v, 'base')}"
        elif mood == "obligative_past":
            aux, rest = "should", f"have {_inflect_en_verb(v, 'pp')}"
        elif mood == "obligative_fut":
            aux, rest = "must", _inflect_en_verb(v, "base")
        elif mood == "imminent":
            aux, rest = be_pres, f"about to {_inflect_en_verb(v, 'base')}"
        elif mood == "conditional":
            if cond_style == "type2":
                aux, rest = "would", f"be {_inflect_en_verb(v, 'pp')}" if passive else _inflect_en_verb(v, "base")
            else:
                aux, rest = "would", f"have been {_inflect_en_verb(v, 'pp')}" if passive else f"have {_inflect_en_verb(v, 'pp')}"
        elif mood == "future_neg":
            aux, rest = "will", f"not {_inflect_en_verb(v, 'base')}"
        elif neg == "neg_past_perf":
            aux, rest = "did", f"not {_inflect_en_verb(v, 'base')}"
        elif neg == "neg_perf":
            aux, rest = have_pres, f"not yet {_inflect_en_verb(v, 'pp')}"
        elif neg == "neg_emph":
            aux, rest = "will", f"not {_inflect_en_verb(v, 'base')}"
        elif neg == "neg_past":
            aux, rest = "did", f"not {_inflect_en_verb(v, 'base')}"
        elif neg == "neg_cess":
            aux, rest = "will", f"no longer {_inflect_en_verb(v, 'base')}"
        elif neg == "neg_pres":
            aux, rest = do_pres, f"not {_inflect_en_verb(v, 'base')}"
        elif neg == "neg_nonfin":
            aux, rest = None, f"without {_inflect_en_verb(v, 'ing')}"
        elif neg == "never_before":
            aux, rest = None, f"never {_inflect_en_verb(v, 'pp')} before"
        elif passive:
            v_pp = _inflect_en_verb(v, "pp")
            if tense == "future":
                aux, rest = "will", f"be {v_pp}"
            elif tense == "past" and aspect == "perf":
                aux, rest = "had", f"been {v_pp}"
            elif tense == "past" and aspect == "prog":
                aux, rest = be_past, f"being {v_pp}"
            elif tense == "past":
                aux, rest = be_past, v_pp
            elif aspect == "perf":
                if prefer_simple_past:
                    aux, rest = be_past, v_pp
                else:
                    aux, rest = have_pres, f"been {v_pp}"
            elif aspect == "prog":
                aux, rest = be_pres, f"being {v_pp}"
            else:
                aux, rest = be_pres, v_pp
        else:
            if tense == "future" and aspect == "perf_prog":
                aux, rest = "will", f"have been {_inflect_en_verb(v, 'ing')}"
            elif tense == "future" and aspect == "prog":
                aux, rest = "will", f"be {_inflect_en_verb(v, 'ing')}"
            elif tense == "future" and aspect == "perf":
                aux, rest = "will", f"have {_inflect_en_verb(v, 'pp')}"
            elif tense == "future":
                aux, rest = "will", _inflect_en_verb(v, "base")
            elif tense == "past" and aspect == "perf_prog":
                aux, rest = "had", f"been {_inflect_en_verb(v, 'ing')}"
            elif tense == "past" and aspect == "perf":
                aux, rest = "had", _inflect_en_verb(v, "pp")
            elif tense == "past" and aspect == "prog":
                aux, rest = be_past, _inflect_en_verb(v, "ing")
            elif tense == "past" and aspect == "habit":
                aux, rest = None, f"used to {_inflect_en_verb(v, 'base')}"
            elif tense == "past":
                aux, rest = None, _inflect_en_verb(v, "past")
            elif aspect == "perf_prog":
                aux, rest = have_pres, f"been {_inflect_en_verb(v, 'ing')}"
            elif aspect == "perf":
                if prefer_simple_past:
                    aux, rest = None, _inflect_en_verb(v, "past")
                else:
                    aux, rest = have_pres, _inflect_en_verb(v, "pp")
            elif aspect == "prog":
                aux, rest = be_pres, _inflect_en_verb(v, "ing")
            elif tense == "present":
                aux, rest = None, _inflect_en_verb(v, "3sg" if (subj_person == 3 and subj_num == "sg") else "base")
            else:
                aux, rest = None, _inflect_en_verb(v, "base")

        # Subtle aspectual modifiers
        if "already" in mods and "already" not in rest and mood != "future_neg" and aspect != "perf":
            pass
        if "already" in mods and "already" not in rest and tense != "future":
            rest = f"already {rest}" if rest else "already"
        if "more" in mods:
            if neg or mood in ("cannot", "obligative_neg", "future_neg"):
                rest = f"{rest} any more".strip()
            else:
                rest = f"{rest} more".strip()
        if "again" in mods:
            rest = f"{rest} again".strip()
        if "completely" in mods:
            rest = f"{rest} completely".strip()
        if "secretly" in mods:
            rest = f"secretly {rest}".strip()
        if "accidentally" in mods:
            rest = f"accidentally {rest}".strip()
        if "first" in mods:
            rest = f"{rest} first".strip()
        if "mutually" in mods:
            if rest.endswith((" in love", " talk", " talking", " talked", " agree", " agreed", " fight", " fought")):
                rest = f"{rest} with each other".strip()
            else:
                rest = f"{rest} each other".strip()

        return aux, rest

    def _select_best_analysis(self, analyses: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Rank morphological parses using POS compatibility."""
        verified = [a for a in analyses if a.get("stem_found")]
        if not verified:
            return None
        if len(verified) == 1:
            return verified[0]

        strict_verbal_sufs = {
            "दों", "दोंमोन", "बाय", "बायमोन", "नायसै", "गोन", "गौमोन", "आखै", "आखैमोन",
            "आखिसै", "आमोन", "आसै", "लिया", "गासिनो", "जा", "थों", "थोंसै", "दो",
            "नांगौ", "नांगौमोन", "नांगोन", "हागौ", "हागौमोन", "नानै", "खो",
            "सान्दि", "जासे", "आसिम", "मोनब्ला", "खां", "जोब", "ग्रो", "खोमा", "फ्लां",
        }
        nominal_cases = {"खौ", "जों", "निफ्राय", "नि", "हा", "आव", "नियाव", "सिम", "फोर", "सोर"}

        def score_parse(a: Dict[str, Any]) -> Tuple[int, int, int]:
            st = a["stem"]
            ent = self._lookup_entry(st)
            pos_l = self._entry_pos_list(ent, st)
            is_v = any(p.startswith("v") for p in pos_l)
            is_n_or_p = any(p in ("n.", "pron.", "num.", "wh.") for p in pos_l)
            is_func = any(p in ("part.", "conj.", "adv.", "interj.", "postp.") for p in pos_l)

            prefs = a.get("prefixes", [])
            sufs = a.get("suffixes", [])
            pref_cats = {p.get("category", "") for p in prefs}
            suf_names = {s.get("suffix", "") for s in sufs}

            pts = 0
            if "negative_imperative" in pref_cats:
                pts += 30 if is_v else -20
            if "numeral_definitive" in pref_cats:
                pts += 25 if (st in BUILTIN_NUMERALS or (hasattr(self.g2p, "is_bodo_numeral") and self.g2p.is_bodo_numeral(st))) else -20

            if suf_names & strict_verbal_sufs:
                if is_v:
                    pts += 25
                elif is_func or st in BUILTIN_PRONOUNS:
                    pts -= 25
                else:
                    pts -= 5

            suf_seq_pre = [s.get("suffix", "") for s in sufs]
            if "ओ" in suf_seq_pre:
                o_idx = suf_seq_pre.index("ओ")
                o_is_final_slot = (o_idx == len(suf_seq_pre) - 1) or (
                    o_idx == len(suf_seq_pre) - 2 and suf_seq_pre[-1] in ("मोन", "ना", "दा")
                )
                personal_o_prons = {"आं", "जों", "नों", "नोंसोर", "बि", "बिसोर"}
                if not o_is_final_slot:
                    pts -= 35
                elif is_v:
                    pts += 20
                elif st in personal_o_prons:
                    pts += 15
                else:
                    pts -= 15

            if suf_names & nominal_cases:
                if is_n_or_p or any(s in ("नाय", "ग्रा", "गिरि") for s in suf_names):
                    pts += 15
                elif is_func:
                    pts -= 10

            suf_seq = [s.get("suffix", "") for s in sufs]
            if "बा" in suf_seq and suf_seq.index("बा") < len(suf_seq) - 1:
                # Conditional -बा is strictly clause-final; never takes -आ/-गौ/-गोन after it (fixes नांबावा = नां+बाव+आ)
                pts -= 40
            if "ना" in suf_seq and suf_seq.index("ना") < len(suf_seq) - 1:
                # Interrogative clitic -ना is strictly word-final; prevents V+नाया misparsing as V+ना+आ [NEG]
                pts -= 50
            if "बाव" in suf_seq and is_v:
                pts += 15
            if st == "नांगौ" and suf_seq == ["मोन"]:
                pts += 25
            if not prefs and st in CORE_GLIDE_VERBS and is_v and any(s in ("ओ", "आ") for s in suf_seq):
                # Prefer core vowel-final verbs (था+यो=थायो 'live/stay', ला+यो 'take', हा+यो 'can')
                # over rarer -य-final homograph verbs (थाय+ो 'bear fruit', लाय+ो 'fetch', हाय+ो)
                pts += 12

            return (pts, -(len(prefs) + len(sufs)), len(st))

        verified.sort(key=score_parse, reverse=True)
        return verified[0]

    def _analyze_single_token(self, raw_tok: str) -> Dict[str, Any]:
        m = PUNCT_STRIP_RE.match(raw_tok)
        lead_p, core, trail_p = (m.group(1), m.group(2), m.group(3)) if m else ("", raw_tok, "")
        norm = self.g2p.normalize_bodo(core)

        if norm in _INDEF_WH_FORMS:
            iw_en, iw_role, iw_case, iw_stem = _INDEF_WH_FORMS[norm]
            iw_tags = ["INDEF"] + ([iw_case] if iw_case else [])
            return {
                "surface": core,
                "norm": norm,
                "lead_punct": lead_p,
                "trail_punct": trail_p,
                "stem": iw_stem,
                "stem_gloss": iw_en,
                "pos": ["pron."] if iw_role != "adv" else ["adv."],
                "ipa": self.g2p.bodo_word_to_ipa(core, suffix_inventory=self.suffix_inv, prefix_inventory=self.prefix_inv),
                "en": iw_en,
                "literal": f"{iw_en}[{'.'.join(iw_tags)}]",
                "is_mwe": False,
                "decomposition": None,
                "features": {
                    "role": iw_role, "case": iw_case, "plural": False,
                    "tense": None, "aspect": None, "mood": None, "voice": "active",
                    "neg": None, "causative": False, "attached_q": False, "wh_kind": None,
                    "focus": [], "modifiers": [], "classifier": None,
                    "tags": iw_tags, "phenomena": ["indefinite_wh_pronoun"],
                },
                "known": True,
            }

        # Check if token is already an exact non-numeral lexical word (e.g. थाइजौ "mango", माबा "something")
        # so classifier+numeral parsing never hijacks ordinary nouns/pronouns.
        pre_entry = self._lookup_entry(norm)
        pre_pos = self._entry_pos_list(pre_entry, norm)
        is_exact_non_numeral_lex = (
            norm in BUILTIN_FUNCTION_WORDS
            or norm in BUILTIN_PRONOUNS
            or (
                pre_entry is not None
                and not _is_metalinguistic_entry(pre_entry)
                and bool(pre_pos)
                and not any(p in ("num.", "ord.") for p in pre_pos)
                and not any(norm.endswith(d) for d in ("से", "नै", "थाम", "ब्रै", "स्नि", "दाइन", "गु", "जि"))
            )
        )

        # Numeral + Currency compound recognition: सेरां (one rupee), नैरां (two rupees), जिरां (ten rupees), etc.
        if (
            hasattr(self.g2p, "parse_bodo_numeral")
            and norm.endswith("रां")
            and len(norm) > len("रां")
            and norm not in BUILTIN_FUNCTION_WORDS
        ):
            num_prefix = norm[: -len("रां")]
            np_curr = self.g2p.parse_bodo_numeral(num_prefix, prefix_inventory=self.prefix_inv)
            if np_curr is not None and not np_curr.get("ordinal") and not np_curr.get("classifier"):
                val = np_curr["value"]
                unit_en = "rupee" if val == 1 else "rupees"
                en_txt = f"{np_curr['en_words']} {unit_en}"
                return {
                    "surface": core,
                    "norm": norm,
                    "lead_punct": lead_p,
                    "trail_punct": trail_p,
                    "stem": "रां",
                    "stem_gloss": unit_en,
                    "pos": ["n."],
                    "ipa": self.g2p.bodo_word_to_ipa(core, suffix_inventory=self.suffix_inv, prefix_inventory=self.prefix_inv),
                    "en": en_txt,
                    "literal": f"{en_txt}[NUM:{np_curr['formatted']}.UNIT:रां]",
                    "is_mwe": False,
                    "decomposition": {
                        "word": norm,
                        "stem": "रां",
                        "stem_found": True,
                        "stem_ipa": "raŋ",
                        "stem_r": ["rang"],
                        "prefixes": [],
                        "suffixes": [],
                        "formula": f"{num_prefix} + रां",
                    },
                    "features": {
                        "role": "noun",
                        "case": None,
                        "plural": val > 1,
                        "tense": None,
                        "aspect": None,
                        "mood": None,
                        "voice": "active",
                        "neg": None,
                        "causative": False,
                        "attached_q": False,
                        "wh_kind": None,
                        "focus": [],
                        "modifiers": [],
                        "classifier": "थाइ",
                        "tags": [f"NUM:{np_curr['formatted']}", "CURRENCY"],
                        "phenomena": ["currency_compound"],
                    },
                    "known": True,
                }

        # Dynamic Bodo numeral / ordinal / classifier+numeral recognition
        if hasattr(self.g2p, "parse_bodo_numeral") and norm not in BUILTIN_WH_WORDS and not is_exact_non_numeral_lex:
            nparsed = self.g2p.parse_bodo_numeral(norm, prefix_inventory=self.prefix_inv)
            if nparsed is not None and nparsed.get("classifier") and norm.endswith("जौ") and not norm.endswith(("सेजौ", "नैजौ", "थामजौ", "ब्रैजौ", "बाजौ", "द\u02bcजौ", "स्निजौ", "दाइनजौ", "गुजौ")):
                nparsed = None
            if nparsed is not None:
                clf = nparsed.get("classifier")
                en_txt = nparsed["en_words"]
                tags = []
                phen = []
                if clf:
                    tags.append(f"CLF:{clf}")
                    phen.append("numeral_definitive")
                    hint = CLASSIFIER_NOUN_HINTS.get(clf, "")
                    if clf == "खेब":
                        en_txt = f"{en_txt} time" if nparsed["value"] == 1 else f"{en_txt} times"
                    elif hint:
                        en_txt = f"{en_txt} {hint}"
                if nparsed["ordinal"]:
                    tags.append(f"ORD:{nparsed['en_ordinal']}")
                    phen.append("ordinal_numeral")
                else:
                    tags.append(f"NUM:{nparsed['formatted']}")
                    if nparsed["value"] >= 20:
                        phen.append("compound_numeral")
                decomp_num = None
                if clf or nparsed["ordinal"]:
                    d_list = self.g2p.decompose_bodo_word(
                        norm,
                        known_roots=self.known_roots,
                        suffix_inventory=self.suffix_inv,
                        prefix_inventory=self.prefix_inv,
                        max_results=1,
                    )
                    if d_list:
                        decomp_num = d_list[0]
                return {
                    "surface": core,
                    "norm": norm,
                    "lead_punct": lead_p,
                    "trail_punct": trail_p,
                    "stem": decomp_num["stem"] if decomp_num else norm,
                    "stem_gloss": en_txt,
                    "pos": ["num."],
                    "ipa": self.g2p.bodo_word_to_ipa(core, suffix_inventory=self.suffix_inv, prefix_inventory=self.prefix_inv),
                    "en": en_txt,
                    "literal": f"{en_txt}[{'.'.join(tags)}]",
                    "is_mwe": False,
                    "decomposition": decomp_num,
                    "features": {
                        "role": "adj" if nparsed["ordinal"] else "quantifier",
                        "case": None,
                        "plural": nparsed["value"] > 1,
                        "tense": None,
                        "aspect": None,
                        "mood": None,
                        "voice": "active",
                        "neg": None,
                        "causative": False,
                        "attached_q": False,
                        "wh_kind": None,
                        "focus": [],
                        "modifiers": [],
                        "classifier": clf,
                        "tags": tags,
                        "phenomena": phen,
                    },
                    "known": True,
                }

        entry = self._lookup_entry(norm)
        decomp = None
        alt_analyses: List[Dict[str, Any]] = []
        prefixes: List[Dict[str, Any]] = []
        suffixes: List[Dict[str, Any]] = []
        stem = norm

        # Detect Bihung meta-linguistic entries ("the present indefinite form of the verb जा")
        # or uninflected-POS verb forms like नायनो ("to look") that MUST decompose morphologically
        force_decomp = _is_metalinguistic_entry(entry)
        if (
            not force_decomp
            and entry is not None
            and norm not in BUILTIN_PRONOUNS
            and norm not in BUILTIN_WH_WORDS
            and "pron." in self._entry_pos_list(entry, norm)
            and norm.endswith(("खौ", "नो", "नि", "जों", "निफ्राय", "नियाव"))
        ):
            force_decomp = True
        if (
            not force_decomp
            and entry is not None
            and norm not in BUILTIN_FUNCTION_WORDS
            and norm.endswith(("या", "वा", "ङा", "आ"))
            and any(p.startswith("v") for p in self._entry_pos_list(entry, norm))
            and str(entry.get("mt") or entry.get("gloss") or "").strip().lower().startswith(("do not ", "does not ", "did not ", "not "))
        ):
            force_decomp = True
        if not force_decomp and entry is not None and not self._entry_pos_list(entry, norm):
            raw_e0 = str((entry.get("e") or [""])[0]).strip().lower()
            if norm.endswith(("नो", "यो", "दों", "बाय", "गोन", "गौमोन", "नानै", "खो", "आखै", "दो")) and (
                raw_e0.startswith("to ") or "bihung" in str(entry.get("source", "")).lower()
            ):
                force_decomp = True

        # Hyphenated reduplications (e.g. गुबुन-गुबुन -> different/various)
        is_redup_adj = False
        if entry is None and "-" in norm:
            h_parts = [hp for hp in norm.split("-") if hp]
            if len(h_parts) == 2 and h_parts[0] == h_parts[1]:
                h_ent = self._lookup_entry(h_parts[0])
                if h_ent is not None:
                    entry = h_ent
                    stem = h_parts[0]
                    is_redup_adj = True

        # Built-in WH words / pronouns / function words stay intact
        if norm not in BUILTIN_WH_WORDS and norm not in BUILTIN_PRONOUNS and norm not in BUILTIN_FUNCTION_WORDS and norm not in BUILTIN_NUMERALS and norm not in self.proper_nouns:
            if entry is None or force_decomp:
                analyses = self.g2p.decompose_bodo_word(
                    norm,
                    known_roots=self.known_roots,
                    suffix_inventory=self.suffix_inv,
                    prefix_inventory=self.prefix_inv,
                    max_results=6,
                )
                alt_analyses = [a for a in analyses if a.get("stem_found")]
                best = self._select_best_analysis(analyses)
                if best is not None:
                    decomp = best
                    stem = decomp["stem"]
                    prefixes = decomp.get("prefixes", [])
                    suffixes = decomp.get("suffixes", [])
                    entry = self._lookup_entry(stem)
                elif DEVANAGARI_RE.search(norm) and len(norm) >= 3:
                    # OOV nominal case stripping (supporting optional trailing focus clitic -सो/-बो/-लʼ)
                    oov_work = norm
                    oov_tail_sufs: List[Dict[str, Any]] = []
                    for f_end, f_canon in (("सो", "सो"), ("बो", "बो"), ("लʼ", "लʼ"), ("ल", "ल")):
                        if oov_work.endswith(f_end) and len(oov_work) > len(f_end) + 2:
                            oov_tail_sufs.append(self.suffix_inv.summarize_surface(f_end, canonical_override=f_canon))
                            oov_work = oov_work[: -len(f_end)]
                            break
                    for sf_end, canon_suf in _OOV_CASE_SUFFIXES:
                        if oov_work.endswith(sf_end) and len(oov_work) > len(sf_end) + 1:
                            cand_stem = oov_work[: -len(sf_end)]
                            if cand_stem.endswith("्"):
                                continue
                            suf_obj = self.suffix_inv.summarize_surface(sf_end, canonical_override=canon_suf)
                            stem = cand_stem
                            suffixes = [suf_obj] + oov_tail_sufs
                            decomp = {
                                "word": norm,
                                "stem": stem,
                                "stem_found": False,
                                "prefixes": [],
                                "suffixes": suffixes,
                                "formula": f"{stem} + " + " + ".join(s["suffix"] for s in suffixes),
                            }
                            break
                    if not suffixes and norm.endswith("ाया") and len(norm) >= 6:
                        suf_obj = self.suffix_inv.summarize_surface("या", canonical_override="आ")
                        stem = norm[:-2]
                        suffixes = [suf_obj]
                        decomp = {
                            "word": norm,
                            "stem": stem,
                            "stem_found": False,
                            "prefixes": [],
                            "suffixes": suffixes,
                            "formula": f"{stem} + {suf_obj['suffix']}",
                        }

        stem_pos = self._entry_pos_list(entry, stem)
        strict_nom_set = {"आव", "नियाव", "निफ्राय", "नि", "हा", "खौ", "जों", "सिम", "फोर", "सोर", "ख्रुइ"}
        all_nom_case_set = strict_nom_set | {"आ", "नो"}
        strict_v_set = {"दों", "दोंमोन", "बाय", "बायमोन", "नायसै", "गोन", "गौमोन", "जा", "आखै", "आखैमोन", "लिया", "गासिनो", "नांगौ", "नानै", "थों", "दो", "खो", "हागौ", "मोनब्ला"}
        s_names_tok = {s.get("suffix", "") for s in suffixes}
        has_non_verb_pos = any(p in ("n.", "pron.", "num.", "adj.", "adv.") for p in stem_pos)
        primary_is_v = bool(stem_pos) and stem_pos[0].startswith("v")
        is_verb_hint = primary_is_v or (any(p.startswith("v") for p in stem_pos) and not has_non_verb_pos) or bool(s_names_tok & strict_v_set) or ("ओ" in s_names_tok and stem not in BUILTIN_PRONOUNS and any(p.startswith("v") for p in stem_pos))
        if (s_names_tok & strict_nom_set) and not (s_names_tok & strict_v_set) and any(p in ("n.", "pron.", "num.", "adj.") for p in stem_pos):
            is_verb_hint = False
        prefer_pos: Optional[str] = None
        if not is_verb_hint and (s_names_tok & all_nom_case_set) and not (s_names_tok & strict_v_set):
            prefer_pos = "n."
        stem_gloss = self._entry_gloss(entry, stem, is_verb=is_verb_hint, prefer_pos=prefer_pos)
        is_oov_translit = False
        if not stem_gloss and DEVANAGARI_RE.search(stem):
            stem_gloss = transliterate_proper_noun(stem, capitalize=True)
            is_oov_translit = True
        feat = self._decode_affixes(stem, stem_pos, stem_gloss, prefixes, suffixes)
        if is_redup_adj and feat["role"] == "adj":
            feat["plural_mod"] = True
        if stem == "गुबुन" and feat.get("case") is not None:
            stem_gloss = "others"
            feat["plural"] = True
        if stem in self.proper_nouns:
            feat["is_proper_noun"] = True
            if stem in self.places:
                feat["is_place"] = True
            if stem in self.female_names:
                feat["gender"] = "female"
            elif stem in self.male_names:
                feat["gender"] = "male"
            if "PROPN" not in feat["tags"]:
                feat["tags"].append("PROPN")
        elif is_oov_translit:
            feat["is_proper_noun"] = True
            if "PROPN" not in feat["tags"]:
                feat["tags"].append("PROPN")
            if "oov_transliteration" not in feat["phenomena"]:
                feat["phenomena"].append("oov_transliteration")

        # Also infer gender from dictionary grammar metadata or common kinship words
        if not feat.get("gender") and entry is not None:
            g_tags = " ".join(str(x).lower() for x in (entry.get("grammar") or []))
            if "feminine" in g_tags:
                feat["gender"] = "female"
            elif "masculine" in g_tags:
                feat["gender"] = "male"
        if not feat.get("gender"):
            if stem in {"आइ", "बिमा", "आयै", "आबै", "आबʼ", "आगै", "बाजै", "हिनजाव", "हिनजावसा", "सिख्ला", "आइजो", "बिसि", "फिसौ"}:
                feat["gender"] = "female"
            elif stem in {"बिफा", "आफा", "आबौ", "आदा", "बिदा", "बाबु", "फंबाय", "हौवा", "हौवासा", "सेंग्रा", "फिसाय"}:
                feat["gender"] = "male"

        if feat["role"] in ("verb", "infinitive_verb", "clause_verb"):
            aux_t, rest_t = self._render_verb_en(stem, stem_gloss, feat)
            en_tok = " ".join(p for p in (aux_t, rest_t) if p)
        elif feat["role"] == "wh":
            en_tok = BUILTIN_WH_WORDS[stem][0]
        elif feat["role"] == "concessive_adj":
            en_tok = f"although {stem_gloss or core}"
        elif feat["role"] in ("conj", "postp", "part", "interj", "adv", "adj"):
            if stem in TRAILING_VOCATIVE_PARTICLES:
                en_tok = ""
                if "VOC" not in feat["tags"]:
                    feat["tags"].append("VOC")
                if "colloquial_vocative" not in feat["phenomena"]:
                    feat["phenomena"].append("colloquial_vocative")
            else:
                en_tok = stem_gloss or core
                if feat.get("neg") == "privative":
                    en_tok = f"non-{en_tok}"
        else:
            en_tok = self._render_nominal_en(stem, stem_gloss, feat)

        lit_core = stem_gloss or core
        tag_str = ".".join(feat["tags"])
        lit_gloss = f"{lit_core}[{tag_str}]" if tag_str else lit_core

        ipa = self.g2p.bodo_word_to_ipa(
            core,
            suffix_inventory=self.suffix_inv,
            prefix_inventory=self.prefix_inv,
            known_stems=self.known_roots,
        )

        return {
            "surface": core,
            "norm": norm,
            "lead_punct": lead_p,
            "trail_punct": trail_p,
            "stem": stem,
            "stem_gloss": stem_gloss,
            "pos": stem_pos,
            "ipa": ipa,
            "en": en_tok,
            "literal": lit_gloss,
            "is_mwe": False,
            "decomposition": decomp,
            "_alt_analyses": alt_analyses,
            "features": feat,
            "known": bool(
                entry is not None
                or stem in BUILTIN_PRONOUNS
                or stem in BUILTIN_FUNCTION_WORDS
                or stem in BUILTIN_NUMERALS
                or stem in BUILTIN_WH_WORDS
                or stem in self.proper_nouns
            ),
        }

    def _reanalyze_with_decomp(self, tok: Dict[str, Any], alt_decomp: Dict[str, Any]) -> Dict[str, Any]:
        """Rebuild a token dictionary using an alternative verified morphological decomposition."""
        stem = alt_decomp["stem"]
        prefixes = alt_decomp.get("prefixes", [])
        suffixes = alt_decomp.get("suffixes", [])
        entry = self._lookup_entry(stem)
        stem_pos = self._entry_pos_list(entry, stem)
        strict_nom_set = {"आव", "नियाव", "निफ्राय", "नि", "हा", "खौ", "जों", "सिम", "फोर", "सोर", "ख्रुइ"}
        all_nom_case_set = strict_nom_set | {"आ", "नो"}
        strict_v_set = {
            "दों", "दोंमोन", "बाय", "बायमोन", "नायसै", "गोन", "गौमोन", "जा",
            "आखै", "आखैमोन", "लिया", "गासिनो", "नांगौ", "नानै",
            "थों", "दो", "खो", "हागौ", "मोनब्ला",
        }
        s_names_tok = {s.get("suffix", "") for s in suffixes}
        has_non_verb_pos = any(p in ("n.", "pron.", "num.", "adj.", "adv.") for p in stem_pos)
        primary_is_v = bool(stem_pos) and stem_pos[0].startswith("v")
        is_verb_hint = (
            primary_is_v
            or (any(p.startswith("v") for p in stem_pos) and not has_non_verb_pos)
            or bool(s_names_tok & strict_v_set)
            or ("ओ" in s_names_tok and stem not in BUILTIN_PRONOUNS and any(p.startswith("v") for p in stem_pos))
        )
        if (s_names_tok & strict_nom_set) and not (s_names_tok & strict_v_set) and any(p in ("n.", "pron.", "num.", "adj.") for p in stem_pos):
            is_verb_hint = False
        prefer_pos: Optional[str] = None
        if not is_verb_hint and (s_names_tok & all_nom_case_set) and not (s_names_tok & strict_v_set):
            prefer_pos = "n."
        stem_gloss = self._entry_gloss(entry, stem, is_verb=is_verb_hint, prefer_pos=prefer_pos)
        feat = self._decode_affixes(stem, stem_pos, stem_gloss, prefixes, suffixes)
        if feat["role"] in ("verb", "infinitive_verb", "clause_verb"):
            aux_t, rest_t = self._render_verb_en(stem, stem_gloss, feat)
            en_tok = " ".join(p for p in (aux_t, rest_t) if p)
        else:
            en_tok = self._render_nominal_en(stem, stem_gloss, feat)
        lit_core = stem_gloss or tok["surface"]
        tag_str = ".".join(feat["tags"])
        rebuilt = dict(tok)
        rebuilt.update({
            "stem": stem,
            "stem_gloss": stem_gloss,
            "pos": stem_pos,
            "en": en_tok,
            "literal": f"{lit_core}[{tag_str}]" if tag_str else lit_core,
            "decomposition": alt_decomp,
            "features": feat,
        })
        return rebuilt

    def _tokenize_and_analyze(self, sentence: str) -> List[Dict[str, Any]]:
        raw_tokens = [t for t in sentence.strip().split() if t]
        out: List[Dict[str, Any]] = []
        i = 0
        n = len(raw_tokens)

        while i < n:
            matched_mwe = None
            max_span = min(self.max_mwe_len, n - i)

            # 1) Special multi-word WH phrases ("बेसेबां गोबाव" -> how long, "बेसेबां गोजान" -> how far)
            if i + 1 < n:
                t0_clean = self.g2p.normalize_bodo(raw_tokens[i].strip("।?!,\"'"))
                t1_clean = self.g2p.normalize_bodo(raw_tokens[i + 1].strip("।?!,\"'"))
                if t0_clean in ("बेसे", "बेसेबां") and t1_clean in ("गोबाव", "गोजान"):
                    en_wh = "how long" if t1_clean == "गोबाव" else "how far"
                    mm1 = PUNCT_STRIP_RE.match(raw_tokens[i + 1])
                    tp1 = mm1.group(3) if mm1 else ""
                    out.append({
                        "surface": f"{raw_tokens[i]} {raw_tokens[i+1]}".strip("।?!,"),
                        "norm": f"{t0_clean} {t1_clean}",
                        "lead_punct": "",
                        "trail_punct": tp1,
                        "stem": f"{t0_clean} {t1_clean}",
                        "stem_gloss": en_wh,
                        "pos": ["wh."],
                        "ipa": self.g2p.bodo_text_to_ipa(f"{t0_clean} {t1_clean}", suffix_inventory=self.suffix_inv, prefix_inventory=self.prefix_inv),
                        "en": en_wh,
                        "literal": f"{en_wh}[WH]",
                        "is_mwe": True,
                        "decomposition": None,
                        "features": {
                            "role": "wh", "case": None, "plural": False, "tense": None,
                            "aspect": None, "mood": None, "voice": "active", "neg": None,
                            "causative": False, "attached_q": False, "wh_kind": "adv",
                            "focus": [], "modifiers": [], "classifier": None,
                            "tags": ["WH"], "phenomena": ["wh_question"],
                        },
                        "known": True,
                    })
                    i += 2
                    continue

            # 2) Longest multi-word idiom / phrase / compound-verb match
            for span in range(max_span, 1, -1):
                chunk = raw_tokens[i : i + span]
                cleaned_toks = []
                lead_p0 = ""
                trail_pn = ""
                ok_punct = True
                for idx_c, ct in enumerate(chunk):
                    mm = PUNCT_STRIP_RE.match(ct)
                    lp, cc, tp = (mm.group(1), mm.group(2), mm.group(3)) if mm else ("", ct, "")
                    if idx_c == 0:
                        lead_p0 = lp
                    if idx_c == span - 1:
                        trail_pn = tp
                    elif tp:
                        ok_punct = False
                        break
                    cleaned_toks.append(self.g2p.normalize_bodo(cc))
                if not ok_punct:
                    continue

                key = tuple(cleaned_toks)
                if key == ("मोजां", "जा") and not any(hc in sentence for hc in _HEALTH_CUES):
                    key = ()
                if key in self.mwe_map:
                    entry = self.mwe_map[key]
                    pos_list = self._entry_pos_list(entry, " ".join(cleaned_toks))
                    is_v = (bool(pos_list) and pos_list[0].startswith("v")) or (
                        any(p.startswith("v") for p in pos_list) and not any(p in ("n.", "adj.", "adv.") for p in pos_list)
                    )
                    gloss = self._entry_gloss(entry, " ".join(cleaned_toks), is_verb=is_v)
                    role = "clause_verb" if str(entry.get("word_type", "")).lower() == "converb" else ("verb" if is_v else ("idiom" if "idiom" in pos_list else ("adv" if "phr." in pos_list else ("adj" if any(p.startswith("adj") for p in pos_list) else "noun"))))
                    phen = ["idiom"] if "idiom" in pos_list else ["multiword_expression"]
                    matched_mwe = (
                        span,
                        {
                            "surface": " ".join(c.strip("।?!,") for c in chunk),
                            "norm": " ".join(cleaned_toks),
                            "lead_punct": lead_p0,
                            "trail_punct": trail_pn,
                            "stem": entry["word"],
                            "stem_gloss": gloss,
                            "pos": pos_list,
                            "ipa": entry.get("ipa", ""),
                            "en": gloss,
                            "literal": f"MWE({gloss})",
                            "is_mwe": True,
                            "decomposition": None,
                            "features": {
                                "role": role, "case": None, "plural": False, "tense": None,
                                "aspect": None, "mood": None, "voice": "active", "neg": None,
                                "causative": False, "attached_q": False, "wh_kind": None,
                                "focus": [], "modifiers": [], "classifier": None,
                                "tags": ["IDIOM" if "idiom" in pos_list else "MWE"],
                                "phenomena": phen,
                            },
                            "known": True,
                        },
                    )
                    break

                last_analyses = self.g2p.decompose_bodo_word(
                    cleaned_toks[-1],
                    known_roots=self.known_roots | self.mwe_tail_roots,
                    suffix_inventory=self.suffix_inv,
                    prefix_inventory=self.prefix_inv,
                    max_results=8,
                )
                mwe_cands = []
                for cand_la in last_analyses:
                    if cand_la.get("stem_found"):
                        cand_key = tuple(cleaned_toks[:-1] + [cand_la["stem"]])
                        if cand_key in self.mwe_map:
                            mwe_cands.append((cand_la, cand_key))
                matched_la = None
                if mwe_cands:
                    def _mwe_cand_score(item):
                        s_seq = [s.get("suffix", "") for s in item[0].get("suffixes", [])]
                        sc = 0
                        if "ना" in s_seq[:-1] or "बा" in s_seq[:-1]:
                            sc -= 50
                        if "नाय" in s_seq and len(s_seq) >= 2 and s_seq[-1] in ("आ", "खौ", "नि", "आव", "जों", "नो"):
                            sc += 20
                        return (sc, -len(s_seq), len(item[0]["stem"]))
                    mwe_cands.sort(key=_mwe_cand_score, reverse=True)
                    matched_la = mwe_cands[0]

                if matched_la is not None:
                    la_chk, key_chk = matched_la
                    sufs_chk = {s.get("suffix", "") for s in la_chk.get("suffixes", [])}
                    if key_chk in {("सान", "ओंखार"), ("अखाफोर", "ओंखार"), ("सान", "हाब"), ("अखाफोर", "हाब")} and "नाय" not in sufs_chk:
                        matched_la = None
                    elif key_chk == ("मोजां", "जा") and not any(hc in sentence for hc in _HEALTH_CUES):
                        matched_la = None
                    elif key_chk == ("थांखि", "ला") and out and out[-1]["features"]["role"] in ("adj", "quantifier", "possessive"):
                        matched_la = None

                if matched_la is not None:
                    la, inf_key = matched_la
                    entry = self.mwe_map[inf_key]
                    pos_list = self._entry_pos_list(entry, " ".join(inf_key))
                    suf_set_mwe = {s.get("suffix", "") for s in la.get("suffixes", [])}
                    strict_v_mwe = {
                        "दों", "दोंमोन", "बाय", "बायमोन", "नायसै", "गोन", "गौमोन", "जा",
                        "आखै", "आखैमोन", "आखिसै", "आमोन", "आसै", "लिया", "गासिनो",
                        "नांगौ", "नांगौमोन", "नांगोन", "नानै", "थों", "थोंसै", "दो", "खो",
                        "हागौ", "हागौमोन", "मोनब्ला", "ब्ला", "बा", "सान्दि", "आसिम",
                    }
                    raw_e0_mwe = str((entry.get("e") or [""])[0]).strip().lower() if isinstance(entry.get("e"), list) else str(entry.get("e") or "").strip().lower()
                    is_v_mwe = (
                        any(p.startswith("v") for p in pos_list)
                        or ("idiom" in pos_list and (raw_e0_mwe.startswith("to ") or bool(suf_set_mwe & strict_v_mwe)))
                        or (not pos_list and (raw_e0_mwe.startswith("to ") or bool(suf_set_mwe & strict_v_mwe)))
                        or bool(suf_set_mwe & strict_v_mwe)
                    )
                    mwe_decode_pos = ["v."] if is_v_mwe else (pos_list if pos_list else ["n."])
                    gloss = self._entry_gloss(entry, " ".join(inf_key), is_verb=is_v_mwe)
                    feat = self._decode_affixes(
                        la["stem"], mwe_decode_pos, gloss, la.get("prefixes", []), la.get("suffixes", [])
                    )
                    if feat["role"] in ("verb", "infinitive_verb", "clause_verb"):
                        feat["phenomena"].append("idiom" if "idiom" in pos_list else "compound_verb")
                        aux_v, rest_v = self._render_verb_en(la["stem"], gloss, feat)
                        en_mwe = " ".join(p for p in (aux_v, rest_v) if p)
                    else:
                        feat["phenomena"].append("idiom" if "idiom" in pos_list else "multiword_expression")
                        en_mwe = self._render_nominal_en(entry["word"], gloss, feat)
                    matched_mwe = (
                        span,
                        {
                            "surface": " ".join(c.strip("।?!,") for c in chunk),
                            "norm": " ".join(cleaned_toks),
                            "lead_punct": lead_p0,
                            "trail_punct": trail_pn,
                            "stem": entry["word"],
                            "stem_gloss": gloss,
                            "pos": pos_list,
                            "ipa": self.g2p.bodo_text_to_ipa(" ".join(cleaned_toks), suffix_inventory=self.suffix_inv, prefix_inventory=self.prefix_inv),
                            "en": en_mwe,
                            "literal": f"MWE({gloss})[{'+'.join(feat['tags'])}]" if feat["tags"] else f"MWE({gloss})",
                            "is_mwe": True,
                            "decomposition": la,
                            "features": feat,
                            "known": True,
                        },
                    )
                    break

            if matched_mwe is not None:
                span, tok_obj = matched_mwe
                out.append(tok_obj)
                i += span
                continue

            # 3) Multi-word Bodo numeral phrase
            matched_num = None
            if hasattr(self.g2p, "parse_bodo_numeral"):
                max_num_span = min(4, n - i)
                for span in range(max_num_span, 1, -1):
                    chunk = raw_tokens[i : i + span]
                    c_words = []
                    lead_p0 = ""
                    trail_pn = ""
                    ok_p = True
                    for idx_c, ct in enumerate(chunk):
                        mm = PUNCT_STRIP_RE.match(ct)
                        lp, cc, tp = (mm.group(1), mm.group(2), mm.group(3)) if mm else ("", ct, "")
                        if idx_c == 0:
                            lead_p0 = lp
                        if idx_c == span - 1:
                            trail_pn = tp
                        elif tp:
                            ok_p = False
                            break
                        c_words.append(cc)
                    if not ok_p:
                        continue
                    phrase_txt = " ".join(c_words)
                    nparsed = self.g2p.parse_bodo_numeral(phrase_txt, prefix_inventory=self.prefix_inv)
                    if nparsed is not None:
                        tag = "ORD" if nparsed["ordinal"] else "NUM"
                        phen = ["ordinal_numeral"] if nparsed["ordinal"] else ["compound_numeral"]
                        en_txt = nparsed["en_words"]
                        matched_num = (
                            span,
                            {
                                "surface": phrase_txt,
                                "norm": self.g2p.normalize_bodo(phrase_txt),
                                "lead_punct": lead_p0,
                                "trail_punct": trail_pn,
                                "stem": phrase_txt,
                                "stem_gloss": en_txt,
                                "pos": ["num."],
                                "ipa": self.g2p.bodo_text_to_ipa(phrase_txt, suffix_inventory=self.suffix_inv, prefix_inventory=self.prefix_inv),
                                "en": en_txt,
                                "literal": f"{en_txt}[{tag}:{nparsed['formatted']}]",
                                "is_mwe": True,
                                "decomposition": None,
                                "features": {
                                    "role": "adj" if nparsed["ordinal"] else "quantifier",
                                    "case": None, "plural": nparsed["value"] > 1,
                                    "tense": None, "aspect": None, "mood": None,
                                    "voice": "active", "neg": None, "causative": False,
                                    "attached_q": False, "wh_kind": None,
                                    "focus": [], "modifiers": [],
                                    "classifier": nparsed.get("classifier"),
                                    "tags": [f"{tag}:{nparsed['formatted']}"],
                                    "phenomena": phen,
                                },
                                "known": True,
                            },
                        )
                        break

            if matched_num is not None:
                span, tok_obj = matched_num
                out.append(tok_obj)
                i += span
            else:
                out.append(self._analyze_single_token(raw_tokens[i]))
                i += 1

        return out

    def _use_saxon_genitive(self, cur: Dict[str, Any], nxt: Dict[str, Any]) -> bool:
        """Decide English Saxon ('s) vs. Analytic (of) genitive according to grammar rules."""
        poss_owner = cur.get("_np_core") or (cur.get("stem_gloss") or cur.get("surface") or "")
        # Never stack "'s" onto a phrase that already uses "of" or "'s"
        if " of " in poss_owner.lower() or "'s" in poss_owner or str(cur.get("en", "")).lower().startswith("of "):
            return False
        # Nominalized actions (V-नायनि) and geographic places prefer analytic "of" ("purpose of my coming")
        if cur["features"].get("mood") == "nominalized" or cur["features"].get("is_place"):
            return False
        # Aboutness / content head nouns ("story of ...", "importance of ...") prefer analytic "of"
        if nxt["stem"] in _OF_HEAD_NOUNS:
            return False
        # Geographic places prefer analytic "of" ("indigenous people of Assam")
        if cur["features"].get("is_place"):
            return False
        # Person proper nouns & time nouns take Saxon "'s" ("Anjay's book", "today's rain")
        if cur["features"].get("is_proper_noun") or cur["stem"] in _TIME_GENITIVE_STEMS:
            return True
        # Known animate / human / animal possessors take Saxon "'s" ("teacher's book", "rat's house")
        if cur["stem"] in ANIMATE_NOUNS or cur["stem"].endswith(("गिरि", "ग्रा")):
            return True
        if _ANIMATE_GLOSS_RE.search(cur.get("stem_gloss") or ""):
            return True
        ent = self._lookup_entry(cur["stem"])
        if ent and any("gender" in str(g).lower() for g in (ent.get("grammar") or [])):
            return True
        # Default for inanimate objects, places, regions, and abstract nouns -> analytic "of"
        return False

    @staticmethod
    def _format_of_possessor(poss_owner: str, cur: Dict[str, Any]) -> str:
        """Add 'the' after 'of' only for bare singular countable concrete/place nouns."""
        low = poss_owner.strip().lower()
        if not low:
            return poss_owner
        if (
            low.startswith(EXISTING_DETERMINER_STARTS)
            or cur["features"].get("plural")
            or cur["features"].get("is_proper_noun")
            or poss_owner[0].isupper()
            or low in NO_THE_NOUNS
            or low in _BARE_ABSTRACT_EN
            or (" " not in low and bool(_ABSTRACT_UNCOUNTABLE_RE.search(low)))
        ):
            return poss_owner
        return f"the {poss_owner}"

    def _assemble_clause_svo(
        self,
        tokens: List[Dict[str, Any]],
        is_question_sent: bool = False,
        is_exclam_sent: bool = False,
        cond_style: str = "type1",
        indirect_wh: bool = False,
        is_continuation: bool = False,
        force_plural_subj: bool = False,
        discourse_gender: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        """Reorder a single Bodo SOV clause into English SVO. Returns (clause_text, lead_subordinator)."""
        if not tokens:
            return "", None

        toks = [dict(t, features=dict(t["features"]), _orig_ref=t) for t in tokens]
        # Peel clause-final colloquial calling particles (लै / ब्रा — untranslated in English)
        while len(toks) >= 2 and toks[-1]["norm"] in TRAILING_VOCATIVE_PARTICLES:
            toks.pop()

        return self._assemble_clause_svo_core(
            toks,
            is_question_sent=is_question_sent,
            is_exclam_sent=is_exclam_sent,
            cond_style=cond_style,
            indirect_wh=indirect_wh,
            is_continuation=is_continuation,
            force_plural_subj=force_plural_subj,
            discourse_gender=discourse_gender,
        )

    def _assemble_clause_svo_core(
        self,
        toks: List[Dict[str, Any]],
        is_question_sent: bool = False,
        is_exclam_sent: bool = False,
        cond_style: str = "type1",
        indirect_wh: bool = False,
        is_continuation: bool = False,
        force_plural_subj: bool = False,
        discourse_gender: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:

        # Special high-frequency Bodo time question: "समा बेसे जाखो?" (incl. common typo जाखौ?)
        norm_seq = [t["norm"] for t in toks]
        if (
            is_question_sent
            and len(norm_seq) == 3
            and norm_seq[0] in ("समा", "सम")
            and norm_seq[1] in ("बेसे", "बेसेबां")
            and norm_seq[2] in ("जाखो", "जाखौ", "जाबाय", "जादों")
        ):
            return "what time is it", None

        # Fix common user typo: clause-final जाखौ? after WH-word (मा जाखौ? -> जाखो = happened)
        if (
            is_question_sent
            and toks
            and toks[-1]["norm"] == "जाखौ"
            and any(t["features"].get("role") == "wh" for t in toks[:-1])
        ):
            toks[-1]["stem"] = "जा"
            toks[-1]["stem_gloss"] = "happen"
            toks[-1]["features"]["role"] = "verb"
            toks[-1]["features"]["tense"] = "past"
            toks[-1]["features"]["mood"] = "interrogative"
            toks[-1]["features"]["case"] = None

        # Detect trailing standalone Yes/No question particle (नामा / ना / दा / से / दाबि)
        is_yn_q = False
        if toks and toks[-1]["norm"] in TRAILING_Q_PARTICLES:
            is_yn_q = True
            toks.pop()

        if not toks:
            return "", None

        # Contextual surname & Bodo-community disambiguation (e.g. प्रेरना बर' -> Prerna Boro; बर' राव -> Bodo language)
        _BODO_COMMUNITY_FOLLOWERS = {"राव", "मानसि", "सुबुं", "हारि", "थुनलाइ", "फरायसालि", "गामि", "बिजाब", "मेथाइ"}
        has_name_cue = any(t["stem"] == "मुं" for t in toks)
        for idx_s, tk_s in enumerate(toks):
            st_s = tk_s["stem"]
            prev_is_propn = idx_s > 0 and bool(toks[idx_s - 1]["features"].get("is_proper_noun"))
            if st_s in self.surnames and (prev_is_propn or (has_name_cue and idx_s > 0)):
                sur_en = self.surnames[st_s]
                tk_s["stem_gloss"] = sur_en
                tk_s["features"]["is_proper_noun"] = True
                if "PROPN" not in tk_s["features"]["tags"]:
                    tk_s["features"]["tags"].append("PROPN")
                tk_s["en"] = self._render_nominal_en(st_s, sur_en, tk_s["features"])
                orig_r = tk_s.get("_orig_ref")
                tag_s = ".".join(tk_s["features"].get("tags") or [])
                tk_s["literal"] = f"{sur_en}[{tag_s}]" if tag_s else sur_en
                if isinstance(orig_r, dict):
                    orig_r["stem_gloss"] = sur_en
                    orig_r["en"] = tk_s["en"]
                    orig_r["literal"] = tk_s["literal"]
                    orig_r["features"] = dict(tk_s["features"])
            elif (
                st_s == "बरʼ"
                and idx_s + 1 < len(toks)
                and toks[idx_s + 1]["stem"] in {"माय", "आबाद", "फोथार", "आखा"}
            ):
                tk_s["stem_gloss"] = "boro paddy"
                tk_s["en"] = "boro paddy"
                tk_s["literal"] = "boro paddy"
                tk_s["features"]["role"] = "adj"
                orig_r = tk_s.get("_orig_ref")
                if isinstance(orig_r, dict):
                    orig_r["stem_gloss"] = "boro paddy"
                    orig_r["en"] = "boro paddy"
                    orig_r["literal"] = "boro paddy"
            elif (
                st_s == "बरʼ"
                and idx_s + 1 < len(toks)
                and toks[idx_s + 1]["stem"] in _BODO_COMMUNITY_FOLLOWERS
            ):
                tk_s["stem_gloss"] = "Bodo"
                tk_s["en"] = "Bodo"
                tk_s["literal"] = "Bodo"
                tk_s["features"]["role"] = "adj"
                orig_r = tk_s.get("_orig_ref")
                if isinstance(orig_r, dict):
                    orig_r["stem_gloss"] = "Bodo"
                    orig_r["en"] = "Bodo"
                    orig_r["literal"] = "Bodo"
                    orig_r["features"] = dict(tk_s["features"])

        # Resolve 3rd-person singular gender pronouns (he/she, him/her, his/her) from clause or discourse gender
        _is_equational_or_naming = (
            has_name_cue
            or toks[-1]["features"]["role"] not in ("verb", "clause_verb")
            or toks[-1]["stem"] in ("दं", "दङ", "दंमोन", "नङा", "नङामोन", "जा")
        )
        _clause_gender: Optional[str] = None
        if _is_equational_or_naming:
            for _tg in reversed(toks):
                if _tg["features"].get("gender") in ("female", "male"):
                    _clause_gender = _tg["features"]["gender"]
                    break
        if _clause_gender is None:
            for _tg in toks:
                if _tg["features"].get("role") == "subject" and _tg["features"].get("gender") in ("female", "male"):
                    _clause_gender = _tg["features"]["gender"]
                    break
        _active_pron_gender = _clause_gender or discourse_gender or self.default_gender
        if _active_pron_gender in ("female", "male"):
            _g_map = (
                {"he/she": "she", "him/her": "her", "his/her": "her"}
                if _active_pron_gender == "female"
                else {"he/she": "he", "him/her": "him", "his/her": "his"}
            )
            for _tp in toks:
                if _tp["stem"] in ("बि", "बियो", "बिथां") and not _tp["features"].get("plural"):
                    _new_en = _tp["en"]
                    for _src_p, _dst_p in _g_map.items():
                        _new_en = _new_en.replace(_src_p, _dst_p)
                    _tp["en"] = _new_en
                    _tp["features"]["gender"] = _active_pron_gender

        # Disambiguate morphological homographs of Noun + -आ (NOM, e.g. सिफा+आ=सिफाया, ना+आ=नाया)
        # vs Verb + -आ (NEG, e.g. सिफाय+आ=सिफाया, नाय+आ=नाया) using Bodo SOV clause position.
        for idx_h, tk in enumerate(toks):
            alts = tk.get("_alt_analyses") or []
            if len(alts) < 2:
                continue
            is_clause_final = (idx_h == len(toks) - 1)
            prev_forces_noun = idx_h > 0 and (
                toks[idx_h - 1]["features"].get("role") in ("possessive", "adj", "quantifier")
                or (toks[idx_h - 1]["stem"] in ("बे", "बै") and toks[idx_h - 1]["features"].get("case") is None)
            )
            chosen_alt = None
            # Case A: Non-clause-final OR preceded by possessive/adj/quantifier/demonstrative -> Nominal (NOM)
            if (not is_clause_final or prev_forces_noun) and tk["features"].get("role") == "verb" and tk["features"].get("neg") == "neg_pres":
                for alt in alts:
                    if alt["stem"] == tk["stem"]:
                        continue
                    alt_sufs = [s.get("suffix", "") for s in alt.get("suffixes", [])]
                    alt_ent = self._lookup_entry(alt["stem"])
                    alt_pos = self._entry_pos_list(alt_ent, alt["stem"])
                    if "आ" in alt_sufs and any(p in ("n.", "pron.", "adj.") for p in alt_pos) and not (alt_pos and alt_pos[0].startswith("v")):
                        chosen_alt = alt
                        break
            # Case B: Clause-final after subject/object (not preceded by possessive/adj/det) -> NEG verb
            elif is_clause_final and not prev_forces_noun and idx_h > 0 and tk["features"].get("case") == "NOM":
                for alt in alts:
                    if alt["stem"] == tk["stem"]:
                        continue
                    alt_sufs = [s.get("suffix", "") for s in alt.get("suffixes", [])]
                    alt_ent = self._lookup_entry(alt["stem"])
                    alt_pos = self._entry_pos_list(alt_ent, alt["stem"])
                    if "आ" in alt_sufs and any(p.startswith("v") for p in alt_pos):
                        chosen_alt = alt
                        break

            if chosen_alt is not None:
                orig_ref = tk.get("_orig_ref")
                rebuilt = self._reanalyze_with_decomp(tk, chosen_alt)
                rebuilt["features"]["phenomena"].append("homograph_nom_vs_neg_verb")
                toks[idx_h] = rebuilt
                # Sync disambiguated parse back to original token for accurate literal gloss & Web-UI breakdown
                if isinstance(orig_ref, dict):
                    for k_sync in ("stem", "stem_gloss", "pos", "en", "literal", "decomposition"):
                        orig_ref[k_sync] = rebuilt[k_sync]
                    orig_ref["features"] = dict(rebuilt["features"])

        # Merge standalone negative imperative "दा" + following verb (e.g. दा गाब, दा थां, दा बुं)
        merged_da: List[Dict[str, Any]] = []
        idx_d = 0
        while idx_d < len(toks):
            if (
                toks[idx_d]["norm"] == "दा"
                and idx_d + 1 < len(toks)
                and toks[idx_d + 1]["features"]["role"] in ("verb", "infinitive_verb", "clause_verb")
                and toks[idx_d + 1]["features"].get("tense") is None
                and toks[idx_d + 1]["features"].get("aspect") is None
            ):
                nxt_v = dict(toks[idx_d + 1])
                nxt_v["features"] = dict(toks[idx_d + 1]["features"])
                nxt_v["features"]["mood"] = "imperative"
                nxt_v["features"]["neg"] = "neg_imp"
                nxt_v["features"]["role"] = "verb"
                nxt_v["features"]["tags"] = ["NEG.IMP"] + list(nxt_v["features"]["tags"])
                nxt_v["features"]["phenomena"] = list(nxt_v["features"]["phenomena"]) + ["negative_imperative"]
                nxt_v["surface"] = f"{toks[idx_d]['surface']} {nxt_v['surface']}"
                merged_da.append(nxt_v)
                idx_d += 2
                continue
            merged_da.append(toks[idx_d])
            idx_d += 1
        toks = merged_da

        # Celestial rise/set disambiguation: सान/अखाफोर + ओंखार -> "rise", + हाब -> "set"
        if any(t["stem"] in _CELESTIAL_NOUNS for t in toks):
            for t_cel in toks:
                if t_cel["stem"] == "ओंखार":
                    t_cel["stem_gloss"] = "rise"
                    t_cel["features"]["phenomena"].append("celestial_rise")
                elif t_cel["stem"] == "हाब":
                    t_cel["stem_gloss"] = "set"
                    t_cel["features"]["phenomena"].append("celestial_set")

        # Phone context disambiguation: थु ("poke/press") -> "dial" when paired with phone/number cues
        _PHONE_CUES = {"फन", "फʼन", "फोन", "फन हर", "फʼन हर", "फोन हर", "नामबार", "नम्बर", "रं नामबार", "रं नम्बर"}
        if any(t["stem"] in _PHONE_CUES for t in toks):
            for t_ph in toks:
                if t_ph["stem"] == "थु":
                    t_ph["stem_gloss"] = "dial"
                    t_ph["features"]["phenomena"].append("phone_dial_disambig")

        # Weather idiom: अखा + verb stem हा ("to rain") -> subject "it" + verb "rain"
        for idx_w in range(len(toks) - 1):
            if toks[idx_w]["stem"] == "अखा" and toks[idx_w + 1]["stem"] == "हा":
                toks[idx_w]["en"] = "it"
                toks[idx_w]["stem_gloss"] = "it"
                toks[idx_w]["features"]["role"] = "subject"
                toks[idx_w + 1]["stem_gloss"] = "rain"
                toks[idx_w + 1]["features"]["phenomena"].append("weather_expression")

        # Merge multi-word Bodo verb complexes BEFORE clause assembly:
        # 1) -नो + हायो/हाया/हादोंमोन/हागौ/हागौमोन (can / cannot / could / may / could have)
        # 2) -नो + नांगौ / नाङा (should/must / should not)
        # 3) -नाय + नङा / नङामोन (Future Negative "will not" / Unreal Negative "would not have")
        # 4) -गासिनो / -बाय / -नानै + दं / था / थादों / थागोन (Continuous / Future Continuous / Perf Continuous)
        if len(toks) >= 2:
            v_prev = toks[-2]
            v_last = toks[-1]
            # Handle attached -ना/-दा on final auxiliary (e.g. हायोना?)
            if v_last["features"].get("attached_q"):
                is_yn_q = True

            # Case 1: Infinitive -नो + हा (ability/possibility modal)
            if v_prev["features"].get("mood") == "infinitive" and v_last["stem"] == "हा":
                f_last = v_last["features"]
                if f_last.get("neg") in ("neg_pres", "neg_perf", "neg_past"):
                    v_prev["features"]["mood"] = "cannot" if f_last.get("tense") != "past" else "could"
                    if f_last.get("tense") == "past":
                        v_prev["features"]["mood"] = None
                        v_prev["features"]["neg"] = "neg_past"
                        v_prev["stem_gloss"] = f"could not {v_prev['stem_gloss']}"
                elif f_last.get("mood") == "conditional":
                    v_prev["features"]["mood"] = "could_have"
                elif f_last.get("mood") == "desiderative" or v_last["norm"] == "हागौ":
                    v_prev["features"]["mood"] = "possibility"
                elif f_last.get("tense") == "past":
                    v_prev["features"]["mood"] = "could"
                else:
                    v_prev["features"]["mood"] = "can"
                v_prev["features"]["role"] = "verb"
                v_prev["features"]["phenomena"].append("modal_ability")
                toks.pop()

            # Case 2: Infinitive -नो + नांगौ / नाङा (obligation modal)
            elif v_prev["features"].get("mood") == "infinitive" and v_last["norm"] in ("नांगौ", "नाङा", "नांगोन", "नांगौमोन"):
                if v_last["norm"] == "नाङा":
                    v_prev["features"]["mood"] = "obligative_neg"
                elif v_last["norm"] == "नांगौमोन":
                    v_prev["features"]["mood"] = "obligative_past"
                elif v_last["norm"] == "नांगोन":
                    v_prev["features"]["mood"] = "obligative_fut"
                else:
                    v_prev["features"]["mood"] = "obligative"
                v_prev["features"]["role"] = "verb"
                v_prev["features"]["phenomena"].append("modal_obligation")
                toks.pop()

            # Case 3: Nominalized -नाय + नङा / नङामोन (Future Negative / Unreal Past Negative)
            elif v_prev["features"].get("mood") == "nominalized" and v_last["norm"] in ("नङा", "नङामोन"):
                if v_last["norm"] == "नङामोन":
                    v_prev["features"]["mood"] = "conditional"
                    v_prev["features"]["neg"] = "neg_past"
                    v_prev["stem_gloss"] = f"not {v_prev['stem_gloss']}"
                else:
                    v_prev["features"]["mood"] = "future_neg"
                v_prev["features"]["role"] = "verb"
                v_prev["features"]["phenomena"].append("future_negative")
                toks.pop()

            # Case 3b: Infinitive -नो + मोन ("get to [V]", e.g. नुनो मोनदोंमोनब्लाबो -> although ... got to see)
            elif v_prev["features"].get("mood") == "infinitive" and v_last["stem"] == "मोन":
                v_last["stem_gloss"] = f"get to {v_prev['stem_gloss']}"
                v_last["features"]["phenomena"].append("infinitive_get_to")
                toks.pop(-2)

            # Case 4: -गासिनो / -बाय / -नानै + दं / दंमोन / थादों / थागोन
            elif v_last["stem"] in ("दं", "दङ", "दंमोन", "था"):
                if v_prev["features"].get("aspect") == "prog":
                    v_prev["features"]["tense"] = v_last["features"].get("tense") or ("past" if v_last["stem"] == "दंमोन" else "present")
                    v_prev["features"]["role"] = "verb"
                    toks.pop()
                elif v_prev["features"].get("aspect") == "perf" and v_last["stem"] == "था":
                    # -बाय थागोन (Future Continuous) / -बाय थादों (Present Perfect Continuous)
                    if v_last["features"].get("tense") == "future":
                        v_prev["features"]["tense"] = "future"
                        v_prev["features"]["aspect"] = "prog"
                        v_prev["features"]["phenomena"].append("future_continuous")
                    elif v_last["features"].get("aspect") == "prog":
                        v_prev["features"]["tense"] = v_last["features"].get("tense") or "present"
                        v_prev["features"]["aspect"] = "perf_prog"
                        v_prev["features"]["phenomena"].append("perfect_continuous")
                    v_prev["features"]["role"] = "verb"
                    toks.pop()

        # Check for temporal postpositions after -नाय (e.g. फरायनाय समाव -> when reading, फैनायनि सिगां -> before coming, जानायनि उनाव -> after eating)
        lead_subord: Optional[str] = None
        if len(toks) >= 2 and toks[-1]["norm"] in ("सिगां", "सिगांनो", "उनाव", "समाव"):
            prev_t = toks[-2]
            if prev_t["features"].get("mood") == "nominalized":
                post_norm = toks[-1]["norm"]
                lead_subord = "before" if post_norm.startswith("सिगां") else ("after" if post_norm == "उनाव" else "when")
                prev_t["features"]["role"] = "verb"
                prev_t["features"]["mood"] = None
                prev_t["features"]["tense"] = "past" if lead_subord in ("after", "when") else "present"
                prev_t["features"]["case"] = None
                toks.pop()

        # Attach regular postpositions (थाखाय, बायदि, लोगोसे, सायाव, सिङाव, खाथियाव, धरि, दारै) to preceding token
        grouped: List[Dict[str, Any]] = []
        for tk in toks:
            if (
                tk["features"]["role"] == "postp"
                and grouped
                and not (
                    tk["norm"] in ("सिगाङाव", "सिगांआव", "उनाव")
                    and grouped[-1]["features"].get("role") == "subject"
                    and grouped[-1]["features"].get("case") != "GEN"
                )
            ):
                prev = grouped[-1]
                prev_base = prev["stem_gloss"] or prev["surface"]
                if prev["stem"] in BUILTIN_PRONOUNS:
                    prev_base = BUILTIN_PRONOUNS[prev["stem"]]["obj"]
                    if prev_base == "him/her" and _active_pron_gender in ("female", "male"):
                        prev_base = "her" if _active_pron_gender == "female" else "him"
                elif prev["features"].get("plural"):
                    prev_base = _pluralize_en_noun(prev_base)
                prev["en"] = f"{tk['en']} {prev_base}"
                prev["features"]["role"] = "oblique"
                if tk["norm"] == "धरि":
                    prev["features"]["phenomena"].append("duration_for")
            else:
                if tk["norm"] in ("सिगाङाव", "सिगांआव"):
                    tk["en"] = "earlier"
                    tk["features"]["role"] = "adv"
                elif tk["norm"] == "उनाव":
                    tk["en"] = "later"
                    tk["features"]["role"] = "adv"
                grouped.append(tk)

        # Reflexive pronoun agreement for गाव (oneself -> myself/himself/herself/themselves; one's own -> her own/his own/their own)
        if any(t["stem"] == "गाव" for t in grouped):
            _ref_subj = next(
                (t for t in grouped if t["features"].get("role") == "subject" and t["stem"] != "गाव"),
                None,
            )
            if _ref_subj is None:
                _ref_subj = next(
                    (t for t in grouped if t["features"].get("role") == "noun" and t["stem"] != "गाव"),
                    None,
                )
            if _ref_subj is None:
                _rp, _rn, _rg = 2, "sg", None
            elif _ref_subj["stem"] in BUILTIN_PRONOUNS:
                _pinfo = BUILTIN_PRONOUNS[_ref_subj["stem"]]
                _rp = _pinfo["person"]
                _rn = "pl" if (_ref_subj["features"].get("plural") or force_plural_subj) else _pinfo["num"]
                _rg = "it" if _ref_subj["stem"] in ("बे", "बेयो", "बै", "बैयो") else (_ref_subj["features"].get("gender") or _active_pron_gender)
            else:
                _rp = 3
                _rn = "pl" if (_ref_subj["features"].get("plural") or force_plural_subj) else "sg"
                _rg = "it" if _ref_subj["stem"] in INANIMATE_NOUNS else (_ref_subj["features"].get("gender") or _active_pron_gender)

            if _rp == 1:
                _refl_en, _refl_poss = ("ourselves", "our own") if _rn == "pl" else ("myself", "my own")
            elif _rp == 2:
                _refl_en, _refl_poss = ("yourselves", "your own") if _rn == "pl" else ("yourself", "your own")
            elif _rn == "pl":
                _refl_en, _refl_poss = ("themselves", "their own")
            elif _rg == "female":
                _refl_en, _refl_poss = ("herself", "her own")
            elif _rg == "male":
                _refl_en, _refl_poss = ("himself", "his own")
            elif _rg == "it":
                _refl_en, _refl_poss = ("itself", "its own")
            else:
                _refl_en, _refl_poss = ("himself/herself", "his/her own")

            _emph_remove: List[int] = []
            _last_stem = grouped[-1]["stem"] if grouped else ""
            for _ri, _t_ref in enumerate(grouped):
                if _t_ref["stem"] != "गाव":
                    continue
                if (
                    _t_ref["norm"] == "गावनो"
                    and _ref_subj is not None
                    and (_last_stem not in DITRANSITIVE_STEMS or (_ri > 0 and grouped[_ri - 1] is _ref_subj))
                ):
                    _ref_subj["features"]["emphatic_refl"] = _refl_en
                    if "emphatic_reflexive" not in _ref_subj["features"]["phenomena"]:
                        _ref_subj["features"]["phenomena"].append("emphatic_reflexive")
                    _emph_remove.append(_ri)
                    continue
                _t_ref["en"] = _t_ref["en"].replace("one's own", _refl_poss).replace("oneself", _refl_en)
                if _t_ref["en"].strip() == "self":
                    _t_ref["en"] = _refl_en
                    _t_ref["features"]["role"] = "adv"
                if "reflexive_pronoun" not in _t_ref["features"]["phenomena"]:
                    _t_ref["features"]["phenomena"].append("reflexive_pronoun")
            for _ri in reversed(_emph_remove):
                grouped.pop(_ri)

        # Domain disambiguation for गरं ("hole" vs "gorge" vs "mountain pass") based on clause geography cues
        clause_stems_all = {t["stem"] for t in grouped}
        if "गरं" in clause_stems_all and (clause_stems_all & GEOGRAPHY_CUES):
            has_route_cue = bool(clause_stems_all & PASS_ROUTE_CUES)
            for k_g, tk_g in enumerate(grouped):
                if tk_g["stem"] == "गरं":
                    # If preceded by हाजो (bare or genitive हाजोनि), use "pass" to avoid redundant "mountain pass of the mountain"
                    prev_is_hajo = k_g > 0 and grouped[k_g - 1]["stem"] == "हाजो"
                    if prev_is_hajo:
                        geo_gloss = "pass" if has_route_cue else "gorge"
                    else:
                        geo_gloss = "mountain pass" if has_route_cue else "gorge"
                    tk_g["stem_gloss"] = geo_gloss
                    tk_g["en"] = self._render_nominal_en("गरं", geo_gloss, tk_g["features"])
                    tk_g["features"]["phenomena"].append("domain_disambiguation_geography")

        # Context-driven adj -> noun promotion for adj./n. homonyms:
        #   - after quantifier/possessive (मोनसे गुदुं -> a hole, न'नि गुदुं -> hole of house)
        #   - OR directly before existential दं/दङ/दंमोन/गैया when preceded by a LOC oblique (नोंनि न'आव गुदुं दं -> There is a hole in your house)
        has_loc_in_clause = any(t["features"].get("case") == "LOC" for t in grouped)
        for k_idx, tk in enumerate(grouped):
            if tk["features"]["role"] == "adj" and k_idx > 0:
                prev_r = grouped[k_idx - 1]["features"]["role"]
                nxt_is_noun = (
                    k_idx + 1 < len(grouped)
                    and grouped[k_idx + 1]["features"]["role"] in ("noun", "subject", "object", "oblique", "possessive")
                )
                nxt_is_exist = (
                    k_idx + 1 < len(grouped)
                    and grouped[k_idx + 1]["stem"] in ("दं", "दङ", "दंमोन", "गैया", "गै")
                )
                if (prev_r in ("quantifier", "possessive") and not nxt_is_noun) or (has_loc_in_clause and nxt_is_exist and not nxt_is_noun):
                    ent_k = self._lookup_entry(tk["stem"])
                    if self._entry_has_pos_sense(ent_k, tk["stem"], "n."):
                        n_gloss = self._entry_gloss(ent_k, tk["stem"], is_verb=False, prefer_pos="n.")
                        if n_gloss:
                            tk["stem_gloss"] = n_gloss
                            tk["en"] = n_gloss
                            tk["features"]["role"] = "noun"
                            tk["features"]["phenomena"].append("homonym_adj_to_noun")

        # Merge school grade phrases: थाखो + numeral (e.g. थाखो बायाव -> "in class five", थाखो जिनैयाव -> "in class twelve")
        k_gr = 0
        while k_gr < len(grouped) - 1:
            g_cur = grouped[k_gr]
            g_nxt = grouped[k_gr + 1]
            nxt_is_num = (
                "num." in g_nxt.get("pos", [])
                or g_nxt["stem"] in BUILTIN_NUMERALS
                or (hasattr(self.g2p, "is_bodo_numeral") and self.g2p.is_bodo_numeral(g_nxt["stem"]))
            )
            if g_cur["stem"] == "थाखो" and nxt_is_num:
                num_core = g_nxt.get("_np_core") or (g_nxt["stem_gloss"] or g_nxt["surface"])
                if not num_core or DEVANAGARI_RE.search(num_core):
                    np_g = self.g2p.parse_bodo_numeral(g_nxt["stem"], prefix_inventory=self.prefix_inv) if hasattr(self.g2p, "parse_bodo_numeral") else None
                    if np_g:
                        num_core = np_g["en_words"]
                grade_core = f"class {num_core}"
                nxt_copy = dict(g_nxt)
                nxt_copy["features"] = dict(g_nxt["features"])
                nxt_copy["stem"] = "थाखो"
                nxt_copy["stem_gloss"] = grade_core
                nxt_copy["_np_core"] = grade_core
                nxt_copy["features"]["phenomena"] = list(nxt_copy["features"].get("phenomena", [])) + ["school_grade_phrase"]
                nxt_copy["en"] = self._wrap_case_prep(
                    grade_core,
                    nxt_copy["features"].get("case"),
                    nxt_copy["features"].get("focus", []),
                )
                grouped[k_gr + 1] = nxt_copy
                grouped.pop(k_gr)
                continue
            k_gr += 1

        # Attach preceding DAT argument to a nominalized verb head (e.g. गुमैनो फन हरनाया -> "calling brother-in-law")
        k_nm = 0
        while k_nm < len(grouped) - 1:
            g_arg = grouped[k_nm]
            g_nmlz = grouped[k_nm + 1]
            if (
                g_arg["features"].get("case") == "DAT"
                and g_nmlz["features"].get("mood") == "nominalized"
                and g_nmlz["features"].get("case") in ("NOM", "ACC", None)
            ):
                arg_txt = g_arg["en"]
                if g_nmlz["stem"] in ("फन हर", "फʼन हर", "फोन हर") and arg_txt.startswith("to "):
                    arg_txt = arg_txt[3:]
                nmlz_copy = dict(g_nmlz)
                nmlz_copy["features"] = dict(g_nmlz["features"])
                nmlz_copy["en"] = f"{g_nmlz['en']} {arg_txt}"
                nmlz_copy["_np_core"] = nmlz_copy["en"]
                if nmlz_copy["features"].get("case") == "NOM":
                    nmlz_copy["features"]["role"] = "subject"
                grouped[k_nm + 1] = nmlz_copy
                grouped.pop(k_nm)
                continue
            k_nm += 1

        # Collapse adjacent reduplicated adjectives (e.g. मोजां मोजां -> "very good")
        k_radj = 0
        while k_radj < len(grouped) - 1:
            if (
                grouped[k_radj]["features"]["role"] == "adj"
                and grouped[k_radj + 1]["features"]["role"] == "adj"
                and grouped[k_radj]["stem"] == grouped[k_radj + 1]["stem"]
                and grouped[k_radj]["features"].get("case") is None
                and grouped[k_radj + 1]["features"].get("case") is None
            ):
                adj_rep = dict(grouped[k_radj])
                adj_rep["features"] = dict(grouped[k_radj]["features"])
                adj_rep["en"] = f"very {adj_rep['en']}"
                adj_rep["stem_gloss"] = adj_rep["en"]
                adj_rep["features"]["phenomena"] = list(adj_rep["features"].get("phenomena", [])) + ["reduplicated_adjective"]
                grouped[k_radj] = adj_rep
                grouped.pop(k_radj + 1)
                continue
            k_radj += 1

        # Merge degree adverbs (जोबोद "very", बारा "too") onto following adjectives
        k_deg = 0
        while k_deg < len(grouped) - 1:
            _is_deg_adv = (
                grouped[k_deg]["norm"] in _DEGREE_ADVERBS
                or grouped[k_deg]["stem"] in _DEGREE_ADVERBS
                or (
                    grouped[k_deg]["features"]["role"] == "adv"
                    and grouped[k_deg]["en"].strip().lower() in {"very", "extremely", "quite", "too", "so", "really"}
                )
            )
            if _is_deg_adv and grouped[k_deg + 1]["features"]["role"] == "adj":
                adj_copy = dict(grouped[k_deg + 1])
                adj_copy["features"] = dict(grouped[k_deg + 1]["features"])
                adj_copy["en"] = f"{grouped[k_deg]['en']} {adj_copy['en']}"
                adj_copy["stem_gloss"] = adj_copy["en"]
                adj_copy["_np_core"] = adj_copy["en"]
                grouped[k_deg + 1] = adj_copy
                grouped.pop(k_deg)
                continue
            k_deg += 1
        
        # Contextual disambiguation for polysemous थांखि ("goal" / "purpose" / "plan" / "decision")
        _clause_stems_tk = {t["stem"] for t in grouped}
        for _ti, _tk_th in enumerate(grouped):
            if _tk_th["stem"] != "थांखि":
                continue
            _prev_is_nmlz = _ti > 0 and grouped[_ti - 1]["features"].get("mood") == "nominalized"
            _new_th_gloss = None
            if _prev_is_nmlz:
                _new_th_gloss = "purpose"
            elif "ला" in _clause_stems_tk:
                _new_th_gloss = "decision"
            elif _clause_stems_tk & {"बानाय", "थियारि", "सालाय"}:
                _new_th_gloss = "plan"
            if _new_th_gloss:
                _tk_th["stem_gloss"] = _new_th_gloss
                _tk_th["en"] = self._render_nominal_en("थांखि", _new_th_gloss, _tk_th["features"])
                _tk_th["features"]["phenomena"].append(f"thangkhi_sense_{_new_th_gloss}")

        # First merge modifiers into possessive nouns left-to-right (e.g. नोंनि + न'नि -> "your house" [GEN, inanimate])
        # so chained possessives like "नोंनि न'नि गुदुङा" stay cleanly grouped!
        k_p = 0
        while k_p < len(grouped) - 1:
            cur_p = grouped[k_p]
            nxt_p = grouped[k_p + 1]
            cur_r = cur_p["features"]["role"]
            if (
                nxt_p["features"]["role"] == "possessive"
                and nxt_p["stem"] not in BUILTIN_PRONOUNS
                and (
                    cur_r in ("possessive", "adj", "quantifier")
                    or (cur_p["stem"] in ("बे", "बै") and cur_p["features"].get("case") is None)
                    or (cur_p["features"].get("is_proper_noun") and nxt_p["features"].get("is_proper_noun") and cur_p["features"].get("case") is None)
                )
            ):
                if nxt_p.get("_np_core"):
                    base_poss = nxt_p["_np_core"]
                elif nxt_p["features"].get("mood") == "nominalized":
                    base_poss = _inflect_en_verb(nxt_p["stem_gloss"] or nxt_p["surface"], "ing")
                else:
                    base_poss = nxt_p["stem_gloss"] or nxt_p["surface"]
                made_poss_pl = bool(nxt_p["features"].get("plural"))
                if (
                    (cur_r == "quantifier" and cur_p["features"].get("plural"))
                    or cur_p["features"].get("plural_mod")
                ) and not made_poss_pl:
                    base_poss = _pluralize_en_noun(base_poss)
                    made_poss_pl = True
                merged_poss = f"{cur_p['en']} {base_poss}"
                nxt_copy = dict(nxt_p)
                nxt_copy["features"] = dict(nxt_p["features"])
                nxt_copy["_np_core"] = merged_poss
                if made_poss_pl:
                    nxt_copy["features"]["plural"] = True
                nxt_copy["en"] = f"{merged_poss}'" if merged_poss.endswith("s") else f"{merged_poss}'s"
                grouped[k_p + 1] = nxt_copy
                grouped.pop(k_p)
                continue
            k_p += 1

        # Merge chained pre-nominal modifiers right-to-left (possessive / adj / quantifier / demonstrative बे,बै / WH-det)
        i = len(grouped) - 2
        while i >= 0:
            cur = grouped[i]
            nxt = grouped[i + 1]
            role = cur["features"]["role"]
            nxt_role = nxt["features"]["role"]
            is_dem = cur["stem"] in ("बे", "बै") and cur["features"].get("case") is None
            is_noun_compound = (
                role == "noun"
                and cur["features"].get("case") is None
                and not cur["features"].get("plural")
                and (
                    nxt["stem"] in ("बिफां", "बिबार", "फिथाइ", "न\u02bc", "गथ\u02bc", "मानसि", "लामा", "दै", "बिजाब", "फोथार", "गुदुं", "गरं", "गब्लं", "दरजा", "सम", "राव")
                    or nxt["features"].get("case") == "NOM"
                )
            )
            is_proper_pair = bool(
                cur["features"].get("is_proper_noun")
                and nxt["features"].get("is_proper_noun")
                and cur["features"].get("case") is None
            )
            is_mod = (
                role in ("possessive", "adj", "quantifier")
                or is_dem
                or is_noun_compound
                or is_proper_pair
                or (role == "wh" and cur["features"].get("wh_kind") in ("det", "what_det"))
            )
            if is_mod and nxt_role in ("noun", "subject", "object", "oblique"):
                mod_txt = cur["en"]
                nxt_case = nxt["features"].get("case")
                # Strip existing case prefix from nxt["en"] so chained modifiers stay inside the preposition
                nxt_core = nxt.get("_np_core") or (
                    _pluralize_en_noun(nxt["stem_gloss"] or nxt["surface"])
                    if nxt["features"].get("plural")
                    else (nxt["stem_gloss"] or nxt["surface"])
                )
                made_plural = bool(nxt["features"].get("plural"))
                if role == "quantifier" and cur["features"].get("plural") and not made_plural:
                    nxt_core = _pluralize_en_noun(nxt_core)
                    made_plural = True
                if cur["norm"] in ("बेसे", "बेसेबां") and nxt["stem"] in ("मानसि", "सुबुं", "बिजाब", "गथ\u02bc", "फरायसा"):
                    mod_txt = "how many"
                    if not made_plural:
                        nxt_core = _pluralize_en_noun(nxt_core)
                        made_plural = True
                elif cur["norm"] in ("बेसे", "बेसेबां"):
                    mod_txt = "how much"
                # Classifier + से (value=1, e.g. बारसे, थायसे, थाइसे, सासे, मोनसे, मासे, गंसे, फांसे) acts as English "a / an"
                # EXCEPTION: Currency nouns (रां / थाखा) with a numeral/classifier count rupees ("one rupee", "two rupees"), NOT "a money"!
                cur_clf = cur["features"].get("classifier")
                cur_clf_canon = cur_clf
                if cur_clf and self.prefix_inv is not None:
                    cur_clf_canon = self.prefix_inv.summarize_surface(cur_clf, preferred_category="numeral_definitive").get("prefix", cur_clf)
                if role == "quantifier" and nxt["stem"] in CURRENCY_NOUNS:
                    nxt_core = "rupees" if cur["features"].get("plural") else "rupee"
                    made_plural = bool(cur["features"].get("plural"))
                elif (
                    role == "quantifier"
                    and (cur_clf in ARTICLE_CLASSIFIERS or cur_clf_canon in ARTICLE_CLASSIFIERS)
                    and not cur["features"].get("plural")
                    and mod_txt.strip().lower() == "one"
                ):
                    mod_txt = _indefinite_article_for(nxt_core)

                # Natural English "<head> of <inanimate/multiword possessor>"
                # Handles both inanimate possessors (नोंनि न'नि गुदुङा -> "the hole of your house")
                # AND multi-word genitive MWEs whose en starts with "of " (सिफा गुदुंनि दुखु -> "pain of the vaginal orifice")
                if (
                    role == "possessive"
                    and cur["stem"] not in BUILTIN_PRONOUNS
                    and not self._use_saxon_genitive(cur, nxt)
                ):
                    if cur.get("_np_core"):
                        poss_raw = cur["_np_core"]
                    elif cur["features"].get("mood") == "nominalized":
                        poss_raw = _inflect_en_verb(cur["stem_gloss"] or cur["surface"], "ing")
                    else:
                        poss_raw = cur["stem_gloss"] or cur["surface"]
                    poss_owner = self._format_of_possessor(poss_raw, cur)
                    if nxt_core.lower().startswith(EXISTING_DETERMINER_STARTS):
                        head_with_det = nxt_core
                    else:
                        head_with_det = f"the {nxt_core}"
                    merged_np = f"{head_with_det} of {poss_owner}"
                elif role == "adj" and re.match(r"^(a|an)\s+", nxt_core, re.IGNORECASE):
                    rest_np = re.sub(r"^(a|an)\s+", "", nxt_core, count=1, flags=re.IGNORECASE)
                    merged_np = f"{_indefinite_article_for(mod_txt)} {mod_txt} {rest_np}"
                else:
                    if cur["features"].get("plural_mod") and not made_plural:
                        nxt_core = _pluralize_en_noun(nxt_core)
                        made_plural = True
                    if role == "possessive" and nxt_core.strip().lower().startswith(mod_txt.strip().lower() + " "):
                        merged_np = nxt_core
                    else:
                        merged_np = f"{mod_txt} {nxt_core}"

                nxt_copy = dict(nxt)
                nxt_copy["features"] = dict(nxt["features"])
                nxt_copy["_np_core"] = merged_np
                if cur_clf:
                    nxt_copy["features"]["classifier"] = cur_clf
                if made_plural:
                    nxt_copy["features"]["plural"] = True
                if role == "wh":
                    nxt_copy["features"]["role"] = "wh"
                    nxt_copy["features"]["wh_kind"] = "obj" if nxt_role == "object" else "det_np"
                nxt_copy["en"] = self._wrap_case_prep(merged_np, nxt_case, nxt["features"].get("focus", []))
                grouped[i + 1] = nxt_copy
                grouped.pop(i)
            i -= 1

        # Merge POST-NOMINAL Bodo classifiers/quantifiers: [Noun] + [Quantifier]
        # e.g., थाखा थायसे -> one rupee, रां थाइसे -> one rupee, मानसि सासे -> a person, मावजि मासे -> a cat
        # NEVER merge pronouns (बेयो, बियो, आं) or LOC/ABL/INS/DAT obliques (न'आव) with a following quantifier!
        chunks: List[Dict[str, Any]] = []
        j = 0
        while j < len(grouped):
            cur = grouped[j]
            if (
                j + 1 < len(grouped)
                and cur["features"]["role"] in ("noun", "subject", "object")
                and cur["stem"] not in BUILTIN_PRONOUNS
                and cur["features"].get("case") in (None, "NOM", "ACC")
                and grouped[j + 1]["features"]["role"] == "quantifier"
            ):
                q_tok = grouped[j + 1]
                q_txt = q_tok["en"]
                q_clf = q_tok["features"].get("classifier")
                q_clf_canon = q_clf
                if q_clf and self.prefix_inv is not None:
                    q_clf_canon = self.prefix_inv.summarize_surface(q_clf, preferred_category="numeral_definitive").get("prefix", q_clf)
                q_plural = bool(q_tok["features"].get("plural"))

                noun_case = cur["features"].get("case") or q_tok["features"].get("case")
                noun_focus = list(cur["features"].get("focus", [])) + list(q_tok["features"].get("focus", []))
                noun_core = cur.get("_np_core") or (cur["stem_gloss"] or cur["surface"])

                if cur["stem"] in CURRENCY_NOUNS:
                    noun_core = "rupees" if q_plural else "rupee"
                else:
                    if q_plural and not cur["features"].get("plural"):
                        noun_core = _pluralize_en_noun(noun_core)
                    elif (
                        (q_clf in ARTICLE_CLASSIFIERS or q_clf_canon in ARTICLE_CLASSIFIERS)
                        and not q_plural
                        and q_txt.strip().lower() == "one"
                    ):
                        q_txt = _indefinite_article_for(noun_core)

                merged_np = f"{q_txt} {noun_core}"
                cur_copy = dict(cur)
                cur_copy["features"] = dict(cur["features"])
                cur_copy["_np_core"] = merged_np
                cur_copy["features"]["plural"] = q_plural or cur["features"].get("plural", False)
                if q_clf:
                    cur_copy["features"]["classifier"] = q_clf
                if noun_case:
                    cur_copy["features"]["case"] = noun_case
                    if noun_case == "ACC":
                        cur_copy["features"]["role"] = "object"
                    elif noun_case == "NOM":
                        cur_copy["features"]["role"] = "subject"
                cur_copy["en"] = self._wrap_case_prep(merged_np, noun_case, noun_focus)
                chunks.append(cur_copy)
                j += 2
                continue
            chunks.append(cur)
            j += 1

        # Clause-final bare nominalized verb with an object/oblique (e.g. नोंखौ लोगो हमनाय -> "meeting you")
        if (
            len(chunks) >= 2
            and chunks[-1]["features"].get("mood") == "nominalized"
            and chunks[-1]["features"].get("case") is None
            and any(c["features"]["role"] in ("object", "oblique", "adv") for c in chunks[:-1])
            and not any(c["features"]["role"] in ("subject", "verb", "clause_verb") for c in chunks[:-1])
        ):
            chunks[-1]["features"]["role"] = "verb"
            chunks[-1]["features"]["mood"] = "gerund"
            chunks[-1]["features"]["phenomena"].append("gerund_complement")
        
        # Clause-final -नो in a question is prospective future ("will ..."), NOT infinitive ("to ...")
        if chunks and chunks[-1]["features"]["role"] == "infinitive_verb":
            if is_question_sent or is_yn_q:
                chunks[-1]["features"]["role"] = "verb"
                chunks[-1]["features"]["mood"] = "prospective_q"
                chunks[-1]["features"]["phenomena"].append("prospective_question")
            else:
                chunks[-1]["features"]["role"] = "verb"

        # Converb MWE (e.g. बरायै बरायै "warmly welcoming") stays pre-inflected
        if chunks and chunks[-1]["features"]["role"] == "clause_verb" and chunks[-1].get("is_mwe") and chunks[-1]["features"].get("mood") is None:
            cvb_tok = chunks.pop()
            subj_parts = [c["en"] for c in chunks if c["features"]["role"] == "subject"]
            obj_parts = [c["en"] for c in chunks if c["features"]["role"] != "subject"]
            return " ".join(subj_parts + [cvb_tok["en"]] + obj_parts).strip(), None

        # Detect Bodo alternative (A-not-A) question: "V-ना V-NEG" or "V ना V-NEG" -> "... or not"
        is_alt_or_not = False
        if (
            len(chunks) >= 2
            and chunks[-1]["features"]["role"] == "verb"
            and chunks[-1]["features"].get("neg")
            and chunks[-2]["features"]["role"] == "verb"
            and chunks[-2]["features"].get("attached_q")
            and not chunks[-2]["features"].get("neg")
            and chunks[-1]["stem"] == chunks[-2]["stem"]
        ):
            chunks.pop()  # drop negative echo; keep affirmative V-ना as main_verb
            is_alt_or_not = True
            is_yn_q = True
        elif (
            len(chunks) >= 3
            and chunks[-1]["features"]["role"] == "verb"
            and chunks[-1]["features"].get("neg")
            and chunks[-2]["norm"] in ("ना", "दा", "नामा")
            and chunks[-3]["features"]["role"] == "verb"
            and not chunks[-3]["features"].get("neg")
            and chunks[-1]["stem"] == chunks[-3]["stem"]
        ):
            chunks.pop()  # drop negative echo
            chunks.pop()  # drop standalone ना/दा/नामा particle
            is_alt_or_not = True
            is_yn_q = True

        # Identify main clause-final verb (regular or subordinating clause_verb like -ब्ला, -मोनब्ला, -ब्लाबो, -नायखाय, -आसिम)
        main_verb = None
        if chunks and chunks[-1]["features"]["role"] in ("verb", "clause_verb"):
            main_verb = chunks.pop()
            if main_verb["features"].get("attached_q"):
                is_yn_q = True
            mv_mood = main_verb["features"].get("mood")
            if mv_mood in ("if_cond", "if_past_perf"):
                lead_subord = "if"
            elif mv_mood == "although":
                lead_subord = "although"
            elif mv_mood == "until":
                lead_subord = "until"
            elif mv_mood == "as_long_as":
                lead_subord = "as long as"
            elif mv_mood == "because_clause":
                lead_subord = "because"

        # Detect concessive adjective clause (e.g. बियो गोरिबब्लाबो -> although he/she is poor)
        concessive_pred = None
        if main_verb is None and chunks and chunks[-1]["features"]["role"] == "concessive_adj":
            concessive_pred = chunks.pop()
            lead_subord = "although"

        # Detect temporal cues for tense disambiguation (मैया -> simple past; -निफ्राय/धरि + -दों -> perfect continuous)
        has_past_time = any(ch["stem"] in PAST_TIME_WORDS or ch["norm"] in PAST_TIME_WORDS for ch in chunks)
        has_since_for = any(
            ch["features"].get("case") == "ABL" and ch["stem"] in ("फुं", "मैया", "हर")
            or "duration_for" in ch["features"].get("phenomena", [])
            for ch in chunks
        )
        if main_verb is not None and has_since_for and main_verb["features"].get("aspect") == "prog":
            main_verb["features"]["aspect"] = "perf_prog"
            main_verb["features"]["phenomena"].append("perfect_continuous")

        # Disambiguate Bodo जा (transitive "eat" vs. intransitive "become / happen / be")
        # Only switch जा away from "eat" when:
        #   - "मा" is present ("What happened?") -> "happen"
        #   - A non-edible predicate complement (adj or non-subject noun) is present -> "be" (conditionals/imperatives) or "become"
        # Otherwise (e.g. "नों जा।", "नों जादो।", "आं ओंखाम जायो।", "बियो जादों।"), जा stays "eat"!
        if main_verb is not None and main_verb["stem"] == "जा":
            is_imp_ja = (
                main_verb["features"].get("mood") == "imperative"
                or main_verb["features"].get("neg") == "neg_imp"
                or (
                    main_verb["features"].get("tense") is None
                    and main_verb["features"].get("aspect") is None
                    and main_verb["features"].get("mood") is None
                    and main_verb["features"].get("neg") is None
                )
            )
            has_edible = any(
                ch["stem"] in EDIBLE_OBJECTS
                or ch["features"].get("case") == "ACC"
                or ch["features"].get("classifier") in ("थाइ", "थाय")
                or bool(EDIBLE_GLOSS_RE.search(ch.get("stem_gloss") or ch.get("en") or ""))
                for ch in chunks
            )
            has_what_subj = any(ch["norm"] == "मा" for ch in chunks)
            has_non_edible_pred = any(
                ch["features"].get("role") in ("adj", "noun")
                and ch["features"].get("case") is None
                and ch["stem"] not in EDIBLE_OBJECTS
                and ch["stem"] not in BUILTIN_PRONOUNS
                and not ch["features"].get("is_proper_noun")
                and (idx_ch > 0 or is_imp_ja)
                for idx_ch, ch in enumerate(chunks)
            ) or any(ch["features"].get("role") == "adj" for ch in chunks)

            if not has_edible:
                if has_what_subj:
                    main_verb["stem_gloss"] = "happen"
                elif has_non_edible_pred:
                    if main_verb["features"].get("mood") in ("if_cond", "if_past_perf") or (
                        is_imp_ja and not main_verb["features"].get("modifiers")
                    ):
                        main_verb["stem_gloss"] = "be"
                    else:
                        main_verb["stem_gloss"] = "become"

        # Contextual disambiguation for था ("live" / "stay") vs थाय ("bear fruit") on glide homographs थायो / थाया
        if main_verb is not None and main_verb["stem"] == "था":
            clause_stems_tha = {ch["stem"] for ch in chunks}
            has_animate_subj = any(
                ch["stem"] in ANIMATE_NOUNS or ch["stem"] in BUILTIN_PRONOUNS
                for ch in chunks
            )
            has_fruit_cue = "फिथाइ" in clause_stems_tha or "फिथाय" in clause_stems_tha or (
                bool(clause_stems_tha & FRUIT_PLANT_CUES) and not has_animate_subj
            )
            if has_fruit_cue and main_verb["norm"] in ("थायो", "थाया", "थायदों", "थायबाय", "थायगोन"):
                # Tree / plant bearing fruit (e.g. बिफाङा फिथाइ थायो -> The tree bears fruit)
                if "फिथाइ" in clause_stems_tha or "फिथाय" in clause_stems_tha:
                    # Avoid redundant "bears fruit fruit": keep verb "bear" when explicit object फिथाइ ("fruit") is present
                    main_verb["stem"] = "थाय"
                    main_verb["stem_gloss"] = "bear"
                else:
                    main_verb["stem"] = "थाय"
                    main_verb["stem_gloss"] = "bear fruit"
                main_verb["features"]["phenomena"].append("homograph_tha_vs_thay")
            elif (
                main_verb["features"].get("tense") == "present"
                and main_verb["features"].get("aspect") == "indef"
                and any(ch["features"].get("case") == "LOC" for ch in chunks)
            ):
                # Habitual present with location (e.g. नाया दैयाव थायो -> The fish lives in water.)
                main_verb["stem_gloss"] = "live"

        # Avoid redundant "lays eggs egg" when verb दै ("lay eggs") already has explicit object बिदै/दावदै ("egg")
        if main_verb is not None and main_verb["stem"] == "दै" and main_verb["stem_gloss"] == "lay eggs":
            if any(ch["stem"] in ("बिदै", "दावदै") for ch in chunks):
                main_verb["stem_gloss"] = "lay"

        # Motion verbs (थां, फै, खार) take directional "to" for -आव locative destinations (e.g. फरायसालियाव -> to school)
        if main_verb is not None and main_verb["stem"] in ("थां", "फै", "खार", "लिंबो"):
            for ch in chunks:
                if ch["features"].get("case") == "LOC" and ch["en"].startswith("in "):
                    ch["en"] = "to " + ch["en"][3:]

        # Ablative time phrase (-निफ्राय on फुं/मैया/हर) -> "since ..." instead of "from ..."
        if has_since_for:
            for ch in chunks:
                if ch["features"].get("case") == "ABL" and ch["stem"] in ("फुं", "मैया", "हर") and ch["en"].startswith("from "):
                    ch["en"] = "since " + ch["en"][5:]

        # Passive voice: convert instrumental -जों agent ("with X") to "by X"
        is_passive = bool(main_verb and main_verb["features"].get("voice") == "passive")
        if is_passive:
            for ch in chunks:
                if ch["features"].get("case") == "INS":
                    raw_agent = (
                        BUILTIN_PRONOUNS[ch["stem"]]["obj"]
                        if ch["stem"] in BUILTIN_PRONOUNS
                        else (ch["stem_gloss"] or ch["surface"])
                    )
                    if raw_agent == "him/her" and _active_pron_gender in ("female", "male"):
                        raw_agent = "her" if _active_pron_gender == "female" else "him"
                    ch["en"] = f"by {raw_agent}"
                    ch["features"]["phenomena"].append("instrumental_agent")

        # Partition chunks: Case-driven Subject detection (Dr. Chainary pp. 117-118: NOM always wins as Subject!)
        lead_interjs: List[str] = []
        vocative_chunks: List[Dict[str, Any]] = []
        wh_chunks: List[Dict[str, Any]] = []
        subject_chunks: List[Dict[str, Any]] = []
        object_chunks: List[Dict[str, Any]] = []
        pred_chunks: List[Dict[str, Any]] = []
        oblique_chunks: List[Dict[str, Any]] = []
        other_chunks: List[Dict[str, Any]] = []

        # Directional हर disambiguation: standalone main verb हर with 1st-person dative (आंनो / जोंनो) means "give (to me/us)"
        if main_verb is not None and main_verb["stem"] == "हर":
            has_1p_dative = any(
                ch["features"].get("case") == "DAT" and ch["stem"] in ("आं", "जों")
                for ch in chunks
            )
            if has_1p_dative:
                main_verb["stem_gloss"] = "give"

        # Pass 1: pull explicit NOM / pronoun subjects first (fixes आबैनो आबौवा ओंखाम संदों!)
        explicit_nom_idx = None
        for idx_c, ch in enumerate(chunks):
            if ch["features"].get("role") == "subject":
                explicit_nom_idx = idx_c
                break

        # Dative-Subject (Experiencer) rule for नां / नांगौ / नाङा ("need/want"):
        # e.g., नोंनो ओंख्रि नांगौ नामा? -> Do you need curry? | आंनो दै नांगौ। -> I need water. | बिनो रां नांगौ। -> He/she needs money.
        is_dative_subj_clause = False
        if main_verb is not None and main_verb["stem"] in DATIVE_SUBJECT_VERBS and explicit_nom_idx is None:
            for idx_c, ch in enumerate(chunks):
                if ch["features"].get("case") == "DAT":
                    low_en = ch["en"].strip().lower()
                    if low_en in DATIVE_TO_NOM_PRON:
                        ch["en"] = DATIVE_TO_NOM_PRON[low_en]
                    elif ch["en"].startswith("to "):
                        ch["en"] = ch["en"][3:]
                    ch["features"]["role"] = "subject"
                    ch["features"]["case"] = "NOM"
                    ch["features"]["phenomena"].append("dative_subject")
                    explicit_nom_idx = idx_c
                    is_dative_subj_clause = True
                    break

        # Detect Imperative clause (implicit 2nd-person subject "you"):
        #   - Explicit imperative / negative imperative mood (-दो, दा-)
        #   - OR bare verb root (no tense, no aspect, no voice, no mood, no neg) with NO Nominative subject/pronoun and NO WH-word
        # In an imperative clause, unmarked nouns (थाखा, रां, सेरां, दरजा) are DIRECT OBJECTS, never subjects!
        is_bare_imperative = (
            main_verb is not None
            and explicit_nom_idx is None
            and not is_passive
            and not is_question_sent
            and not is_yn_q
            and not any(ch["features"].get("role") == "wh" for ch in chunks)
            and (
                main_verb["features"].get("mood") == "imperative"
                or main_verb["features"].get("neg") == "neg_imp"
                or (
                    main_verb["features"].get("tense") is None
                    and main_verb["features"].get("aspect") is None
                    and main_verb["features"].get("mood") is None
                    and main_verb["features"].get("neg") is None
                    and main_verb["stem"] not in ("दं", "दङ", "गैया", "नङा", "नां", "नांगौ", "नाङा")
                )
            )
        )

        has_clause_body = (
            main_verb is not None
            or concessive_pred is not None
            or any(c["features"]["role"] not in ("interj", "vocative", "part") for c in chunks)
        )
        has_vocative_tok = any(c["features"]["role"] == "vocative" for c in chunks)

        for idx_c, ch in enumerate(chunks):
            r = ch["features"]["role"]
            if r == "interj":
                if has_vocative_tok:
                    lead_interjs.append(ch["en"] + ",")
                elif not has_clause_body:
                    lead_interjs.append(ch["en"])
                else:
                    lead_interjs.append(ch["en"] + ("!" if is_exclam_sent else ","))
            elif r == "vocative":
                vocative_chunks.append(ch)
            elif r == "part" and ch["norm"] in TRAILING_VOCATIVE_PARTICLES:
                continue
            elif r == "wh":
                wh_chunks.append(ch)
            elif idx_c == explicit_nom_idx:
                subject_chunks.append(ch)
            elif r == "subject" and ch["stem"] in _INDEF_OBJ_PRONOUNS:
                object_chunks.append(ch)
            elif r == "object":
                object_chunks.append(ch)
            elif r in ("oblique", "adv"):
                oblique_chunks.append(ch)
            elif (
                r == "noun"
                and not subject_chunks
                and explicit_nom_idx is None
                and not is_passive
                and not is_bare_imperative
                and not is_dative_subj_clause
                and not (
                    is_continuation
                    and main_verb is not None
                    and ch["stem"] not in ANIMATE_NOUNS
                    and ch["stem"] not in BUILTIN_PRONOUNS
                    and not ch["features"].get("is_proper_noun")
                )
                and not any(w["features"].get("case") == "NOM" or w["features"].get("wh_kind") == "subj" for w in wh_chunks)
            ):
                subject_chunks.append(ch)
            elif r in ("noun", "adj", "idiom", "quantifier"):
                if (
                    main_verb is None
                    or main_verb["stem"] in ("दं", "दङ", "नङा", "जा")
                    or (r == "adj" and main_verb["stem"] == "खालाम")
                ):
                    pred_chunks.append(ch)
                else:
                    object_chunks.append(ch)
            else:
                other_chunks.append(ch)

        # Negative-polarity English object pronouns (जेबो -> anything, रावबो -> anyone) under negation/questions
        is_neg_or_q_clause = bool(
            is_yn_q
            or is_question_sent
            or (
                main_verb is not None
                and (main_verb["features"].get("neg") or main_verb["stem"] in ("गैया", "गै", "नङा", "नङामोन", "नाङा"))
            )
        )
        if is_neg_or_q_clause:
            for o_ch in object_chunks:
                if o_ch["stem"] in ("जेबो", "रावबो") and o_ch["stem"] in BUILTIN_PRONOUNS:
                    o_ch["en"] = BUILTIN_PRONOUNS[o_ch["stem"]]["obj"]

        # Fold kinship/address vocatives (e.g. आयैलै, आदालै, आफालै) into leading address slot
        for v_ch in vocative_chunks:
            if has_clause_body:
                lead_interjs.append(v_ch["en"] + ",")
            else:
                lead_interjs.append(v_ch["en"])

        # If clause is a WH-subject question (e.g., "सोर फैदों?", "मा जाखो?", "मा नांगौ?"), WH acts as subject
        wh_is_subject = (
            bool(wh_chunks)
            and not subject_chunks
            and wh_chunks[0]["features"].get("wh_kind") in ("subj", "what_det", "det_np")
        )

        # Infer subject person & number for English verb agreement
        subj_person, subj_num = 3, "sg"
        if subject_chunks:
            s0 = subject_chunks[0]
            if s0["stem"] in BUILTIN_PRONOUNS:
                pinfo = BUILTIN_PRONOUNS[s0["stem"]]
                subj_person = pinfo["person"]
                subj_num = "pl" if s0["features"].get("plural") else pinfo["num"]
            elif s0["features"].get("plural"):
                subj_num = "pl"
        elif wh_is_subject and wh_chunks[0]["features"].get("plural"):
            subj_num = "pl"
        if force_plural_subj:
            subj_num = "pl"
        if not subject_chunks and main_verb is not None and "mutually" in main_verb["features"].get("modifiers", []):
            subj_num = "pl"

        be_copula = "am" if (subj_person == 1 and subj_num == "sg") else ("are" if (subj_num == "pl" or subj_person == 2) else "is")

        # Bare-stem predicate disambiguation (e.g. नोंनि न'आ गब्लं। -> "Your house is hollow."):
        # In Bodo, a declarative clause with a 3rd-person NOM subject CANNOT end in an uninflected bare verb stem;
        # if the dictionary tagged it as verb (or n./adj./v. homonym), demote it to a zero-copula predicate!
        if (
            main_verb is not None
            and not is_question_sent
            and not is_yn_q
            and subject_chunks
            and subj_person == 3
            and main_verb["stem"] not in ("दं", "दङ", "दंमोन", "गैया", "गै", "नङा", "नङामोन", "नांगौ", "नाङा", "नां")
            and main_verb["features"].get("tense") is None
            and main_verb["features"].get("aspect") is None
            and main_verb["features"].get("mood") is None
            and main_verb["features"].get("neg") is None
            and main_verb["features"].get("voice") == "active"
            and not main_verb["features"].get("causative")
            and not main_verb["features"].get("tags")
        ):
            mv_ent = self._lookup_entry(main_verb["stem"])
            if self._entry_has_pos_sense(mv_ent, main_verb["stem"], "adj."):
                adj_g = self._entry_gloss(mv_ent, main_verb["stem"], is_verb=False, prefer_pos="adj.")
                if adj_g:
                    main_verb["stem_gloss"] = adj_g
                    main_verb["en"] = adj_g
                main_verb["features"]["role"] = "adj"
                pred_chunks.append(main_verb)
                main_verb = None
            elif self._entry_has_pos_sense(mv_ent, main_verb["stem"], "n.") or main_verb["stem"] in HOMONYM_POS_FALLBACK:
                n_g = self._entry_gloss(mv_ent, main_verb["stem"], is_verb=False, prefer_pos="n.")
                if n_g:
                    main_verb["stem_gloss"] = n_g
                    main_verb["en"] = n_g
                main_verb["features"]["role"] = "noun"
                pred_chunks.append(main_verb)
                main_verb = None

        # Handle Exclamatory degree sentence: बाह! बिबारआ बेसेबां समायना! -> Wow! How beautiful flower is!
        if is_exclam_sent and wh_chunks and any(w["norm"] in ("बेसे", "बेसेबां") for w in wh_chunks):
            deg_adj = " ".join(p["en"] for p in pred_chunks)
            subj_txt = " ".join(s["en"] for s in subject_chunks)
            lead_txt = " ".join(lead_interjs)
            ex_core = f"How {deg_adj} {subj_txt} {be_copula}".strip()
            return " ".join(p for p in (lead_txt, ex_core) if p), None

        # Apply definite article "the" to Nominative-marked singular countable subjects (e.g. बिबारा -> the flower, गथ'आ -> the child)
        for s_ch in subject_chunks:
            if s_ch["stem"] not in BUILTIN_PRONOUNS:
                s_ch["en"] = _add_definite_the(s_ch["en"], s_ch["features"], is_pronoun=False)
            if s_ch["features"].get("emphatic_refl"):
                s_ch["en"] = f"{s_ch['en']} {s_ch['features']['emphatic_refl']}"

        # Disambiguate बियो ("he/she" vs "this / it") when equated to an inanimate predicate/classifier (e.g. बियो बारसे समायना बिबार। -> This is a beautiful flower.)
        if subject_chunks and subject_chunks[0]["norm"] in ("बियो", "बि"):
            pred_all = pred_chunks + object_chunks
            is_inanimate_pred = any(
                p["features"].get("classifier") in INANIMATE_CLASSIFIERS
                or p["stem"] in INANIMATE_NOUNS
                for p in pred_all
            )
            if is_inanimate_pred and main_verb is None:
                subject_chunks[0]["en"] = "this"

        # Helper to format infinitive verbs after predicate adjectives ("beautiful to look at")
        def _fmt_adj_inf(tok_inf: Dict[str, Any]) -> str:
            txt = tok_inf["en"]
            base_v = (tok_inf.get("stem_gloss") or "").strip().lower()
            if base_v.startswith("to "):
                base_v = base_v[3:].strip()
            prep = EN_ADJ_INF_PREPS.get(base_v)
            if prep and txt.startswith("to ") and not txt.endswith(f" {prep}"):
                return f"{txt} {prep}"
            return txt

        # In zero-copula equational sentences with an inanimate subject + uninflected homonym predicate (e.g. नोंनि न'आ गब्लं।),
        # prefer the adjective sense ("hollow") over bare singular noun ("hole") when available!
        if main_verb is None and subject_chunks and pred_chunks:
            p0 = pred_chunks[0]
            if (
                (p0["features"]["role"] == "noun" or p0["stem"] in HOMONYM_POS_FALLBACK)
                and p0["features"].get("case") is None
                and not p0["features"].get("plural")
                and not p0["features"].get("classifier")
                and p0.get("_np_core") is None
            ):
                p0_ent = self._lookup_entry(p0["stem"])
                if self._entry_has_pos_sense(p0_ent, p0["stem"], "adj."):
                    adj_g = self._entry_gloss(p0_ent, p0["stem"], is_verb=False, prefer_pos="adj.")
                    if adj_g:
                        p0["stem_gloss"] = adj_g
                        p0["en"] = adj_g
                        p0["features"]["role"] = "adj"

        # Handle Zero-Copula Equational Sentences (no main verb):
        # e.g., नोंनि मुङा मा? -> What is your name? | बिबारा नायनो समायना। -> The flower is beautiful to look at.
        if main_verb is None:
            if concessive_pred is not None:
                subj_txt = " ".join(s["en"] for s in subject_chunks)
                adj_txt = concessive_pred["stem_gloss"] or concessive_pred["surface"]
                return f"{subj_txt} {be_copula} {adj_txt}".strip(), lead_subord

            inf_after_pred = " ".join(
                _fmt_adj_inf(oc) for oc in other_chunks if oc["features"]["role"] == "infinitive_verb"
            )

            if wh_chunks:
                wh_txt = " ".join(w["en"] for w in wh_chunks)
                subj_txt = " ".join(s["en"] for s in subject_chunks)
                pred_txt = " ".join(p["en"] for p in pred_chunks + object_chunks)
                obl_txt = " ".join(o["en"] for o in oblique_chunks)
                lead_txt = " ".join(lead_interjs)
                parts = [lead_txt, wh_txt, be_copula, subj_txt, pred_txt, inf_after_pred, obl_txt]
                return " ".join(p for p in parts if p).strip(), lead_subord

            if subject_chunks and (pred_chunks or object_chunks or oblique_chunks):
                if subj_num == "pl":
                    for p_ch in pred_chunks:
                        if (
                            p_ch["features"].get("role") == "noun"
                            and not p_ch["features"].get("plural")
                            and not p_ch["features"].get("is_proper_noun")
                            and not re.match(r"^(a|an|one)\s+", p_ch["en"], re.IGNORECASE)
                        ):
                            if " of " in p_ch["en"]:
                                left_p, right_p = p_ch["en"].split(" of ", 1)
                                p_ch["en"] = f"{_pluralize_en_noun(left_p)} of {right_p}"
                            else:
                                p_ch["en"] = _pluralize_en_noun(p_ch["en"])
                            p_ch["features"]["plural"] = True
                subj_txt = " ".join(s["en"] for s in subject_chunks)
                pred_txt = " ".join(p["en"] for p in pred_chunks + object_chunks)
                obl_txt = " ".join(o["en"] for o in oblique_chunks)
                lead_txt = " ".join(lead_interjs)
                parts = [lead_txt, subj_txt, be_copula, pred_txt, inf_after_pred, obl_txt]
                return " ".join(p for p in parts if p).strip(), lead_subord

            # Fallback fragment — DO NOT duplicate interjections/vocatives already in lead_interjs!
            non_interj = [
                c["en"] for c in chunks
                if c["features"]["role"] not in ("interj", "vocative")
                and not (c["features"]["role"] == "part" and c["norm"] in TRAILING_VOCATIVE_PARTICLES)
                and c["en"]
            ]
            return " ".join(lead_interjs + non_interj).strip(), lead_subord

        # Subjectless inanimate WH-NP with an agentive transitive verb ("मा ओंख्रि संदों?" -> "What curry is being cooked?")
        if (
            wh_is_subject
            and wh_chunks[0]["features"].get("wh_kind") == "det_np"
            and wh_chunks[0]["stem"] not in ANIMATE_NOUNS
            and main_verb["stem"] in AGENTIVE_TRANSITIVE_VERBS
            and main_verb["features"].get("voice") == "active"
            and not main_verb["features"].get("causative")
        ):
            main_verb["features"]["voice"] = "passive"
            main_verb["features"]["phenomena"].append("subjectless_wh_passive")

        # Promote -बाव "more" modifier onto the direct object when an object exists:
        # e.g., नोंनो ओंख्रि नांबावगौ नामा? -> Do you need more curry? | आंनो ओंख्रि नांबावा। -> I do not need any more curry.
        if "more" in main_verb["features"].get("modifiers", []) and object_chunks:
            is_neg_v = bool(main_verb["features"].get("neg") or main_verb["stem"] == "नाङा")
            obj0_en = object_chunks[0]["en"]
            if obj0_en.lower().startswith("one "):
                object_chunks[0]["en"] = "one more " + obj0_en[4:]
            elif is_neg_v:
                object_chunks[0]["en"] = f"any more {obj0_en}"
            else:
                object_chunks[0]["en"] = f"more {obj0_en}"
            main_verb["features"]["modifiers"] = [m for m in main_verb["features"]["modifiers"] if m != "more"]

        # Causative object extraction (for -हो: make [obj] [V1])
        caus_obj_txt = None
        if main_verb["features"].get("causative") and main_verb["stem"] not in ("जा", "नु") and object_chunks:
            caus_obj_txt = object_chunks.pop(0)["en"]

        # Resultative ADJ + खालाम -> "make [OBJ] [ADJ]" (e.g. गावखौ मोजां खालाम -> make yourself good)
        if main_verb["stem"] == "खालाम" and any(p["features"].get("role") == "adj" for p in pred_chunks):
            main_verb["stem_gloss"] = "make"
            main_verb["features"]["phenomena"].append("resultative_make")

        # Subjectless temporal clauses (before/after/when + V-नायनि सिगां/उनाव/समाव) take English gerund ("before making ...")
        if lead_subord in ("before", "after", "when") and not subject_chunks:
            main_verb["features"]["mood"] = "gerund"

        # Subjectless obligative clauses (-नांगौ / -नांगोन) supply generic "you" in English ("you should ...")
        if (
            main_verb["features"].get("mood") in ("obligative", "obligative_neg", "obligative_past", "obligative_fut")
            and not subject_chunks
            and not wh_chunks
            and not is_passive
        ):
            subject_chunks.append({"stem": "नों", "en": "you", "features": {"role": "subject", "plural": False}})
            subj_person, subj_num = 2, "sg"

        # Hoist -ग्रो ("first") to the end of the clause so objects/predicates aren't split ("make yourself good first")
        clause_trailing_mods: List[str] = []
        if "first" in main_verb["features"].get("modifiers", []):
            clause_trailing_mods.append("first")
            main_verb["features"]["modifiers"] = [m for m in main_verb["features"]["modifiers"] if m != "first"]

        # Disambiguate फराय ("read" vs. "study") with school/college/class locatives and no reading object
        if main_verb["stem"] == "फराय" and not object_chunks:
            if any(
                ob["stem"] in ("कलेज", "कʼलेज", "खलेज", "फरायसालि", "थाखो", "स्कुल", "इस्कुल")
                or "school_grade_phrase" in ob["features"].get("phenomena", [])
                for ob in oblique_chunks
            ):
                main_verb["stem_gloss"] = "study"
                main_verb["features"]["phenomena"].append("academic_study")

        # Render main verb into (aux, rest)
        v_aux, v_rest = self._render_verb_en(
            main_verb["stem"],
            main_verb["stem_gloss"],
            main_verb["features"],
            subj_person=subj_person,
            subj_num=subj_num,
            cond_style=cond_style,
            prefer_simple_past=has_past_time,
            caus_obj=caus_obj_txt,
        )

        # Existential "there is / there are" when subject is an indefinite WH-quantifier ("बे गामियाव बेसेबां मानसि दङ?")
        if main_verb["stem"] in ("दं", "दङ", "दंमोन") and wh_is_subject:
            wh_txt = " ".join(w["en"] for w in wh_chunks)
            obl_txt = " ".join(o["en"] for o in oblique_chunks)
            cop = v_aux or be_copula
            return " ".join(p for p in (wh_txt, cop, "there", obl_txt) if p).strip(), lead_subord

        # Existential "There is/are [NP] [in LOC]" when LOC comes with an indefinite non-pronoun noun + दं/दङ/दंमोन
        # e.g., नोंनि न'आव गुदुं दं। -> There is a hole in your house. | गुदुङाव दै दं। -> There is water in the hole.
        if (
            main_verb["stem"] in ("दं", "दङ", "दंमोन")
            and not wh_chunks
            and not is_question_sent
            and not is_yn_q
            and subject_chunks
            and subject_chunks[0]["stem"] not in BUILTIN_PRONOUNS
            and subject_chunks[0]["features"].get("case") is None
            and any(o["features"].get("case") == "LOC" for o in oblique_chunks)
            and not pred_chunks
        ):
            s0_ex = subject_chunks[0]
            subj_txt = " ".join(s["en"] for s in subject_chunks)
            if (
                not s0_ex["features"].get("plural")
                and not subj_txt.lower().startswith(EXISTING_DETERMINER_STARTS)
                and subj_txt.lower() not in NO_THE_NOUNS
            ):
                subj_txt = f"{_indefinite_article_for(subj_txt)} {subj_txt}"
            obl_txt = " ".join(o["en"] for o in oblique_chunks)
            cop = v_aux or be_copula
            return " ".join(p for p in (lead_interjs + ["there", cop, subj_txt, obl_txt]) if p).strip(), lead_subord

        # Optative fronting: इसोरा नोंखौ मोजां खालामथों -> May God make you good
        if main_verb["features"].get("mood") == "optative" and v_aux == "may":
            parts = (
                lead_interjs
                + ["may"]
                + [s["en"] for s in subject_chunks]
                + [v_rest]
                + [o["en"] for o in object_chunks]
                + [p["en"] for p in pred_chunks]
                + [ob["en"] for ob in oblique_chunks]
            )
            return " ".join(p for p in parts if p).strip(), lead_subord

        # WH-Question Assembly (Fronting + Auxiliary Inversion!)
        if wh_chunks:
            wh_txt = " ".join(w["en"] for w in wh_chunks)
            lead_txt = " ".join(lead_interjs)
            obj_txt = " ".join(o["en"] for o in object_chunks)
            pred_txt = " ".join(p["en"] for p in pred_chunks)
            obl_txt = " ".join(ob["en"] for ob in oblique_chunks)

            if wh_is_subject:
                # Subject WH: "Who is coming?", "What happened?" -> NO do-inversion
                verb_full = " ".join(p for p in (v_aux, v_rest) if p)
                parts = [lead_txt, wh_txt, verb_full, obj_txt, pred_txt, obl_txt]
                return " ".join(p for p in parts if p).strip(), lead_subord

            # Non-subject WH: WH + AUX + SUBJECT + VERB_REST + OBJECT + OBLIQUES
            subj_txt = " ".join(s["en"] for s in subject_chunks)
            inv_aux = v_aux
            inv_rest = v_rest
            if inv_aux is None:
                # Add English do-support (does/do/did) while preserving verb modifiers (more/again/etc.)!
                if main_verb["features"].get("tense") == "past":
                    inv_aux = "did"
                else:
                    inv_aux = "does" if (subj_person == 3 and subj_num == "sg") else "do"
                f_base = dict(main_verb["features"], tense="present", aspect="indef")
                _, inv_rest = self._render_verb_en(
                    main_verb["stem"], main_verb["stem_gloss"], f_base,
                    subj_person=1, subj_num="pl", cond_style=cond_style, caus_obj=caus_obj_txt,
                )

            # Handle "where ... from" cleanly
            if wh_txt == "where ... from":
                wh_txt = "where"
                obl_txt = f"{obl_txt} from".strip()

            inf_txt = " ".join(
                oc["en"] for oc in other_chunks if oc["features"]["role"] == "infinitive_verb"
            )
            if indirect_wh:
                verb_decl = " ".join(p for p in (v_aux, v_rest) if p)
                parts = [lead_txt, wh_txt, subj_txt, verb_decl, inf_txt, obj_txt, pred_txt, obl_txt]
            else:
                parts = [lead_txt, wh_txt, inv_aux, subj_txt, inv_rest, inf_txt, obj_txt, pred_txt, obl_txt]
            return " ".join(p for p in parts if p).strip(), lead_subord

        # Yes/No Question Assembly (Auxiliary Inversion!)
        if is_yn_q or (is_question_sent and not wh_chunks and subject_chunks):
            subj_txt = " ".join(s["en"] for s in subject_chunks)
            obj_txt = " ".join(o["en"] for o in object_chunks)
            pred_txt = " ".join(p["en"] for p in pred_chunks)
            obl_txt = " ".join(ob["en"] for ob in oblique_chunks)
            inv_aux = v_aux
            inv_rest = v_rest
            if inv_aux is None and inv_rest.lower().startswith(("do not ", "does not ", "did not ")):
                inv_aux, inv_rest = inv_rest.split(" ", 1)
            elif inv_aux is None:
                if main_verb["features"].get("tense") == "past":
                    inv_aux = "did"
                else:
                    inv_aux = "does" if (subj_person == 3 and subj_num == "sg") else "do"
                f_base = dict(main_verb["features"], tense="present", aspect="indef")
                _, inv_rest = self._render_verb_en(
                    main_verb["stem"], main_verb["stem_gloss"], f_base,
                    subj_person=1, subj_num="pl", cond_style=cond_style, caus_obj=caus_obj_txt,
                )
            inf_txt = " ".join(
                oc["en"] for oc in other_chunks if oc["features"]["role"] == "infinitive_verb"
            )
            alt_tail = "or not" if is_alt_or_not else ""
            parts = lead_interjs + [inv_aux, subj_txt, inv_rest, inf_txt, obj_txt, pred_txt, obl_txt, alt_tail]
            return " ".join(p for p in parts if p).strip(), lead_subord

        # English prepositional-object verbs (e.g. ने / नेथ' "wait" + ACC -> "wait for [me]", नाय "look" -> "look at")
        obj_prep = EN_PREP_OBJECT_VERBS.get(main_verb["stem"]) if main_verb else None
        if main_verb is not None:
            mv_gloss_low = (main_verb["stem_gloss"] or "").strip().lower()
            if mv_gloss_low.startswith("to "):
                mv_gloss_low = mv_gloss_low[3:].strip()
            if obj_prep is None:
                if mv_gloss_low == "wait":
                    obj_prep = "for"
                elif mv_gloss_low == "look":
                    obj_prep = "at"
                elif mv_gloss_low == "listen":
                    obj_prep = "to"
            elif main_verb["stem"] == "खोना" and "listen" not in mv_gloss_low:
                obj_prep = None

        # Natural sentence-final "too" instead of "also" on clause-final object/oblique (e.g. "me also" -> "me too")
        if object_chunks and not oblique_chunks and object_chunks[-1]["en"].endswith(" also"):
            object_chunks[-1]["en"] = object_chunks[-1]["en"][:-5] + " too"
        elif oblique_chunks and oblique_chunks[-1]["en"].endswith(" also"):
            oblique_chunks[-1]["en"] = oblique_chunks[-1]["en"][:-5] + " too"

        # Bare comparative (-निख्रुइ) without a comparative adjective -> "over X" (e.g. importance of contentment over luxury)
        has_comp_adj = any(
            re.search(r"\b(more|less|better|worse|bigger|smaller|higher|lower|faster|slower|older|younger)\b", c.get("en", ""), re.I)
            for c in (object_chunks + pred_chunks + oblique_chunks)
        )
        if not has_comp_adj:
            for ob in oblique_chunks:
                if ob["features"].get("case") == "COMP" and ob["en"].startswith("than "):
                    ob["en"] = "over " + ob["en"][5:]

        # Standard Declarative / Imperative SVO Assembly
        verb_full = " ".join(p for p in (v_aux, v_rest) if p)
        out_parts: List[str] = []
        out_parts.extend(lead_interjs)
        for s in subject_chunks:
            out_parts.append(s["en"])
        for oc in other_chunks:
            if oc["features"]["role"] == "verb" and main_verb is not None:
                # Leading serial imperative (e.g. "रथ' आंखौबो नेथ'" -> "Wait a bit, wait for me too")
                out_parts.append(oc["en"] + ",")
            elif oc["features"]["role"] != "infinitive_verb":
                out_parts.append(oc["en"])
        # Ditransitive pronominal dative promotion: "give [obj] to me" -> "give me [obj]"
        ditrans_iobj = None
        if main_verb is not None and main_verb["stem"] in DITRANSITIVE_STEMS and object_chunks:
            for idx_ob, ob in enumerate(oblique_chunks):
                if ob["features"].get("case") == "DAT" and ob["en"].lower() in PRONOMINAL_DATIVE_EN:
                    ditrans_iobj = PRONOMINAL_DATIVE_EN[ob["en"].lower()]
                    oblique_chunks.pop(idx_ob)
                    break

        # Clean transitive "dial someone" (drop "to ") and avoid "with each other with a wrong number" -> "through ..."
        if main_verb is not None and main_verb.get("stem_gloss") == "dial":
            for ob_d in oblique_chunks:
                if ob_d["features"].get("case") == "DAT" and ob_d["en"].startswith("to "):
                    ob_d["en"] = ob_d["en"][3:]
        if main_verb is not None and "mutually" in main_verb["features"].get("modifiers", []) and "with each other" in verb_full:
            for ob_i in oblique_chunks:
                if ob_i["features"].get("case") == "INS" and ob_i["en"].startswith("with "):
                    ob_i["en"] = "through " + ob_i["en"][5:]
        if (
            main_verb is not None
            and main_verb["features"].get("mood") == "conj_part"
            and subject_chunks
            and subject_chunks[-1]["features"].get("mood") == "nominalized"
            and out_parts
        ):
            out_parts[-1] = out_parts[-1] + ","
        if verb_full:
            out_parts.append(verb_full)
        if ditrans_iobj:
            out_parts.append(ditrans_iobj)
        for idx_o, o in enumerate(object_chunks):
            if idx_o == 0 and obj_prep and not o["en"].startswith(f"{obj_prep} "):
                out_parts.append(f"{obj_prep} {o['en']}")
            else:
                out_parts.append(o["en"])
        for p in pred_chunks:
            p_en = p["en"]
            if (
                main_verb is not None
                and main_verb["stem"] == "जा"
                and main_verb["stem_gloss"] in ("be", "become")
                and p["features"].get("role") == "noun"
                and not p["features"].get("plural")
                and not p["features"].get("is_proper_noun")
                and p["features"].get("case") is None
                and p["features"].get("mood") != "nominalized"
                and p_en
                and not p_en.strip().lower().startswith(EXISTING_DETERMINER_STARTS)
                and p_en.strip().lower() not in NO_THE_NOUNS
                and p_en.strip().lower() not in _BARE_ABSTRACT_EN
                and (p.get("stem_gloss") or "").strip().lower() not in NO_THE_NOUNS
                and (p.get("stem_gloss") or "").strip().lower() not in _BARE_ABSTRACT_EN
            ):
                p_en = f"{_indefinite_article_for(p_en)} {p_en}"
            out_parts.append(p_en)
        for oc in other_chunks:
            if oc["features"]["role"] == "infinitive_verb":
                out_parts.append(oc["en"])
        for ob in oblique_chunks:
            out_parts.append(ob["en"])
        out_parts.extend(clause_trailing_mods)

        return " ".join(p for p in out_parts if p).strip(), lead_subord

    def translate_sentence(self, sentence: str, discourse_gender: Optional[str] = None) -> Dict[str, Any]:
        """Translate a single Bodo sentence into a draft English sentence + full token analysis."""
        raw = sentence.strip()
        if not raw:
            return {
                "brx": "", "en_draft": "", "en_literal": "",
                "tokens": [], "idioms": [], "phenomena": [], "coverage": 1.0,
            }

        is_q = raw.endswith("?")
        is_ex = raw.endswith("!")
        end_punct = "?" if is_q else ("!" if is_ex else ("." if raw.endswith(("।", ".")) else ""))

        analyzed = self._tokenize_and_analyze(raw)

        # --- Special Pattern A: Indirect Narration (... होननानै बुंबाय / सोंबाय) ---
        quot_idx = next((idx for idx, t in enumerate(analyzed) if t["norm"] in QUOTATIVE_MARKERS), None)
        if quot_idx is not None and quot_idx >= 2 and quot_idx < len(analyzed) - 1:
            rep_verb_tok = analyzed[-1]
            if rep_verb_tok["stem"] in ("बुं", "सों", "सान", "खिन्था", "थिन", "खावलाय"):
                # Split leading reporter subject (+ optional dative addressee like आंनो / फरायसाफोरखौ) from quoted speech
                prefix_toks = analyzed[:quot_idx]
                rep_subj: List[Dict[str, Any]] = []
                quoted_toks: List[Dict[str, Any]] = []
                if prefix_toks:
                    rep_subj.append(prefix_toks[0])
                    if len(prefix_toks) > 2 and prefix_toks[1]["features"].get("case") in ("DAT", "ACC") and prefix_toks[1]["stem"] in ("आं", "नों", "बि", "गथ\u02bc", "फरायसा"):
                        rep_subj.append(prefix_toks[1])
                        quoted_toks = prefix_toks[2:]
                    else:
                        quoted_toks = prefix_toks[1:]

                if quoted_toks:
                    rep_en, _ = self._assemble_clause_svo(rep_subj + [rep_verb_tok], is_question_sent=False)
                    q_has_wh = any(t["features"].get("role") == "wh" for t in quoted_toks)
                    q_has_da_imp = (
                        len(quoted_toks) >= 2
                        and quoted_toks[-2]["norm"] == "दा"
                        and quoted_toks[-1]["features"].get("role") in ("verb", "infinitive_verb")
                    )
                    q_has_yn = (
                        not q_has_da_imp
                        and (
                            quoted_toks[-1]["features"].get("attached_q")
                            or quoted_toks[-1]["norm"] in TRAILING_Q_PARTICLES
                        )
                    )
                    q_is_imp = (
                        q_has_da_imp
                        or quoted_toks[-1]["features"].get("neg") == "neg_imp"
                        or quoted_toks[-1]["features"].get("mood") == "imperative"
                    )

                    if q_is_imp:
                        q_en, _ = self._assemble_clause_svo(quoted_toks, is_question_sent=False)
                        if q_en.startswith("do not "):
                            linker_q = f"not to {q_en[7:]}"
                        else:
                            linker_q = f"to {q_en}"
                        en_draft = f"{rep_en} {linker_q}"
                    elif q_has_wh:
                        q_en, _ = self._assemble_clause_svo(quoted_toks, is_question_sent=True, indirect_wh=True)
                        en_draft = f"{rep_en} {q_en}"
                    elif q_has_yn or rep_verb_tok["stem"] == "सों":
                        q_en, _ = self._assemble_clause_svo(quoted_toks, is_question_sent=False)
                        en_draft = f"{rep_en} if {q_en}"
                    else:
                        q_en, _ = self._assemble_clause_svo(quoted_toks, is_question_sent=False)
                        en_draft = f"{rep_en} that {q_en}"

                    en_draft = en_draft.strip()
                    if en_draft:
                        en_draft = en_draft[0].upper() + en_draft[1:]
                        if end_punct and not en_draft.endswith((".", "?", "!")):
                            en_draft += end_punct

                    phens = ["indirect_narration"]
                    for t in analyzed:
                        for ph in t["features"].get("phenomena", []):
                            if ph not in phens:
                                phens.append(ph)
                    known_cnt = sum(1 for t in analyzed if t["known"])
                    return {
                        "brx": raw,
                        "en_draft": en_draft,
                        "en_literal": " ".join(t["literal"] for t in analyzed),
                        "tokens": analyzed,
                        "idioms": [{"brx": t["surface"], "en": t["en"], "pos": t["pos"]} for t in analyzed if t["is_mwe"]],
                        "phenomena": phens,
                        "coverage": round(known_cnt / len(analyzed), 3) if analyzed else 1.0,
                    }

        # --- Special Pattern B: Tag Question (", नङा ना?" / ", नंगौ ना?") ---
        tag_suffix = ""
        if len(analyzed) >= 3 and analyzed[-2]["norm"] in ("नङा", "नंगौ") and analyzed[-1]["norm"] in ("ना", "नामा", "दा"):
            tag_neg = analyzed[-2]["norm"] == "नङा"
            analyzed_core = analyzed[:-2]
            _tag_g = next((t["features"].get("gender") for t in analyzed_core if t["features"].get("gender")), discourse_gender) or self.default_gender
            _tag_p = "she" if _tag_g == "female" else ("he" if _tag_g == "male" else "he/she")
            tag_suffix = f", isn't {_tag_p}?" if tag_neg else f", is {_tag_p}?"
            is_q = False
            end_punct = ""
        else:
            analyzed_core = analyzed

        # --- Special Pattern C: Medial Equational Copula जाबाय ("X-आ(नो) जाबाय Y" -> "X is [that] Y") ---
        jabay_idx = next(
            (
                idx for idx, t in enumerate(analyzed_core)
                if 0 < idx < len(analyzed_core) - 1
                and t["norm"] == "जाबाय"
                and not any(lt["features"]["role"] in ("verb", "clause_verb") for lt in analyzed_core[:idx])
            ),
            None,
        )
        if jabay_idx is not None:
            lhs_toks = analyzed_core[:jabay_idx]
            rhs_toks = analyzed_core[jabay_idx + 1 :]
            if lhs_toks and lhs_toks[-1]["stem"] == "थांखि":
                rhs_last_mood = rhs_toks[-1]["features"].get("mood") if rhs_toks else None
                rhs_has_fut = any(rt["features"].get("tense") == "future" for rt in rhs_toks)
                lhs_has_nmlz = any(lt["features"].get("mood") == "nominalized" for lt in lhs_toks[:-1])
                chosen_th = None
                if lhs_has_nmlz or rhs_last_mood in ("infinitive", "nominalized"):
                    chosen_th = "purpose"
                elif rhs_has_fut:
                    chosen_th = "plan"
                if chosen_th:
                    lhs_toks = [dict(t, features=dict(t["features"])) for t in lhs_toks]
                    lhs_toks[-1]["stem_gloss"] = chosen_th
                    lhs_toks[-1]["en"] = self._render_nominal_en("थांखि", chosen_th, lhs_toks[-1]["features"])

            lhs_en, _ = self._assemble_clause_svo(lhs_toks, is_question_sent=False, discourse_gender=discourse_gender)
            if lhs_toks and lhs_toks[-1]["features"].get("case") == "NOM" and lhs_toks[-1]["stem"] not in BUILTIN_PRONOUNS:
                lhs_en = _add_definite_the(lhs_en, lhs_toks[-1]["features"], is_pronoun=False)

            rhs_en, rhs_sub = self._assemble_clause_svo(rhs_toks, is_question_sent=is_q, discourse_gender=discourse_gender)
            if rhs_sub:
                rhs_en = f"{rhs_sub} {rhs_en}".strip()

            lhs_is_pl = bool(lhs_toks and lhs_toks[-1]["features"].get("plural"))
            cop_eq = "are" if lhs_is_pl else "is"
            rhs_is_finite = any(
                rt["features"]["role"] == "verb"
                and rt["features"].get("mood") not in ("infinitive", "gerund", "nominalized")
                for rt in rhs_toks
            )
            linker_eq = f"{cop_eq} that" if rhs_is_finite else cop_eq
            en_draft = f"{lhs_en} {linker_eq} {rhs_en}".strip()
            en_draft = re.sub(r"\s+([,?!.])", r"\1", en_draft)
            if tag_suffix:
                en_draft = en_draft.rstrip(",. ") + tag_suffix
            if en_draft:
                en_draft = en_draft[0].upper() + en_draft[1:]
                if end_punct and not en_draft.endswith((".", "?", "!")):
                    en_draft += end_punct

            analyzed_core[jabay_idx]["literal"] = "is[COP]"
            phens = ["equational_copula_jabay"]
            for t in analyzed:
                for ph in t["features"].get("phenomena", []):
                    if ph not in phens:
                        phens.append(ph)
            gram_slots = []
            for t in analyzed:
                p0 = t["pos"][0].rstrip(".").upper() if t["pos"] else t["features"]["role"].upper()
                tags_t = ".".join(t["features"].get("tags") or [])
                gram_slots.append(f"{p0}[{tags_t}]" if tags_t else p0)
            known_cnt = sum(1 for t in analyzed if t["known"])
            for t_clean in analyzed:
                t_clean.pop("_alt_analyses", None)
                t_clean.pop("_orig_ref", None)
            return {
                "brx": raw,
                "en_draft": en_draft,
                "en_literal": " ".join(t["literal"] for t in analyzed),
                "grammatical_analysis": " + ".join(gram_slots),
                "resolved_gender": discourse_gender,
                "ambiguities": [],
                "verified_match": self.verified_tm.get(self.g2p.normalize_bodo(raw).rstrip("।.?! ")),
                "tokens": analyzed,
                "idioms": [{"brx": t["surface"], "en": t["en"], "pos": t["pos"]} for t in analyzed if t["is_mwe"]],
                "phenomena": phens,
                "coverage": round(known_cnt / len(analyzed), 3) if analyzed else 1.0,
            }
        
        # Detect Conditional Type 2 vs Type 3 across the whole sentence
        has_goumwn = any(t["features"].get("mood") == "conditional" for t in analyzed_core)
        has_mwnbla = any(t["features"].get("mood") == "if_past_perf" for t in analyzed_core)
        cond_style = "type3" if has_mwnbla else ("type2" if has_goumwn else "type1")

        # Split into clauses on conjunctions, commas, and subordinating clause-verbs (-ब्ला, -मोनब्ला, -ब्लाबो, -नानै, -नायखाय, -आसिम, -नायनि सिगां/उनाव)
        clauses: List[Tuple[Optional[str], List[Dict[str, Any]]]] = []
        cur_clause: List[Dict[str, Any]] = []
        pending_conj: Optional[str] = None

        for idx_t, tk in enumerate(analyzed_core):
            if tk["norm"] in QUOTATIVE_MARKERS and cur_clause and idx_t < len(analyzed_core) - 1:
                clauses.append((f"{pending_conj} saying that".strip() if pending_conj and pending_conj != "," else "saying that", cur_clause))
                pending_conj = ","
                cur_clause = []
                continue

            if tk["norm"] in CLAUSE_SPLITTERS and cur_clause:
                clauses.append((pending_conj, cur_clause))
                pending_conj = tk["en"]
                cur_clause = []
                continue

            cur_clause.append(tk)
            is_not_last = (idx_t < len(analyzed_core) - 1)
            if is_not_last and (
                tk["features"]["role"] in ("clause_verb", "concessive_adj")
                or (tk["norm"] in ("सिगां", "सिगांनो", "उनाव", "समाव") and len(cur_clause) >= 2 and cur_clause[-2]["features"].get("mood") == "nominalized")
            ):
                clauses.append((pending_conj, cur_clause))
                pending_conj = ","
                cur_clause = []
            elif "," in tk["trail_punct"] and cur_clause and is_not_last:
                clauses.append((pending_conj, cur_clause))
                pending_conj = ","
                cur_clause = []
        if cur_clause:
            clauses.append((pending_conj, cur_clause))

        rendered_clauses: List[str] = []
        for idx_cl, (conj, c_toks) in enumerate(clauses):
            is_last_cl = (idx_cl == len(clauses) - 1)
            prev_is_coord_subj = (
                conj == "and"
                and idx_cl > 0
                and not any(
                    pt["features"]["role"] in ("verb", "clause_verb", "concessive_adj", "infinitive_verb")
                    for pt in clauses[idx_cl - 1][1]
                )
            )
            c_en, lead_sub = self._assemble_clause_svo(
                c_toks,
                is_question_sent=(is_q and is_last_cl),
                is_exclam_sent=(is_ex and is_last_cl),
                cond_style=cond_style,
                is_continuation=(idx_cl > 0 and not prev_is_coord_subj),
                force_plural_subj=prev_is_coord_subj,
                discourse_gender=discourse_gender,
            )
            if not c_en:
                continue
            if lead_sub:
                c_en = f"{lead_sub} {c_en}"
            if conj == ",":
                if rendered_clauses and not rendered_clauses[-1].endswith(("and", ",")):
                    rendered_clauses[-1] = rendered_clauses[-1] + ","
                rendered_clauses.append(c_en)
            elif conj:
                rendered_clauses.append(f"{conj} {c_en}")
            else:
                rendered_clauses.append(c_en)

        en_draft = " ".join(rendered_clauses).strip()
        en_draft = re.sub(r"\s+([,?!.])", r"\1", en_draft)
        if tag_suffix:
            en_draft = en_draft.rstrip(",. ") + tag_suffix
        if en_draft:
            en_draft = en_draft[0].upper() + en_draft[1:]
            if end_punct and not en_draft.endswith((".", "?", "!")):
                en_draft += end_punct

        en_literal = " ".join(t["literal"] for t in analyzed)
        idioms = [
            {"brx": t["surface"], "en": t["en"], "pos": t["pos"]}
            for t in analyzed
            if t["is_mwe"]
        ]
        phenomena_set: List[str] = []
        for t in analyzed:
            for ph in t["features"].get("phenomena", []):
                if ph not in phenomena_set:
                    phenomena_set.append(ph)
        if tag_suffix and "tag_question" not in phenomena_set:
            phenomena_set.append("tag_question")
        if len(clauses) > 1 and "complex_or_compound_sentence" not in phenomena_set:
            phenomena_set.append("complex_or_compound_sentence")

        # Ambiguity detection for isolated polysemous single words (e.g. bare "जा" -> "Eat / become (ambiguous)")
        # and isolated morphophonological homographs (e.g. bare "सिफाया" = सिफाय+आ [NEG] vs सिफा+आ [NOM])
        ambiguities: List[Dict[str, Any]] = []
        if len(analyzed) == 1:
            t0 = analyzed[0]
            if t0["norm"] in POLYSEMOUS_WORDS and not t0["features"].get("tags"):
                senses = POLYSEMOUS_WORDS[t0["norm"]]
                ambiguities.append({
                    "token": t0["surface"],
                    "senses": senses,
                    "note": "Isolated polysemous word; add subject or complement for contextual disambiguation.",
                })
                en_draft = f"{senses[0].capitalize()} / {senses[1]} (ambiguous)"
                if "lexical_ambiguity" not in phenomena_set:
                    phenomena_set.append("lexical_ambiguity")
            elif len(t0.get("_alt_analyses") or []) >= 2 and (t0["features"].get("neg") == "neg_pres" or t0["features"].get("case") == "NOM"):
                for alt in t0["_alt_analyses"]:
                    if alt["stem"] == t0["stem"]:
                        continue
                    alt_sufs = [s.get("suffix", "") for s in alt.get("suffixes", [])]
                    if "आ" not in alt_sufs:
                        continue
                    alt_ent = self._lookup_entry(alt["stem"])
                    alt_pos = self._entry_pos_list(alt_ent, alt["stem"])
                    if t0["features"].get("neg") == "neg_pres" and any(p in ("n.", "pron.", "adj.") for p in alt_pos) and not (alt_pos and alt_pos[0].startswith("v")):
                        nom_g = self._entry_gloss(alt_ent, alt["stem"], is_verb=False, prefer_pos="n.")
                        senses = [t0["en"], f"the {nom_g}"]
                        ambiguities.append({
                            "token": t0["surface"],
                            "senses": senses,
                            "note": f"Morphological homograph: {t0['stem']}+आ (NEG verb) vs. {alt['stem']}+आ (NOM noun).",
                        })
                        en_draft = f"{senses[0].capitalize()} / {senses[1]} (ambiguous)"
                        if "morphological_homograph" not in phenomena_set:
                            phenomena_set.append("morphological_homograph")
                        break
                    if t0["features"].get("case") == "NOM" and any(p.startswith("v") for p in alt_pos):
                        alt_rebuilt = self._reanalyze_with_decomp(t0, alt)
                        senses = [f"the {t0['en']}" if not t0["en"].startswith("the ") else t0["en"], alt_rebuilt["en"]]
                        ambiguities.append({
                            "token": t0["surface"],
                            "senses": senses,
                            "note": f"Morphological homograph: {t0['stem']}+आ (NOM noun) vs. {alt['stem']}+आ (NEG verb).",
                        })
                        en_draft = f"{senses[0].capitalize()} / {senses[1]} (ambiguous)"
                        if "morphological_homograph" not in phenomena_set:
                            phenomena_set.append("morphological_homograph")
                        break

        # Structured grammatical analysis summary (e.g. "PRON + VERB [IMP]")
        gram_slots = []
        for t in analyzed:
            p0 = t["pos"][0].rstrip(".").upper() if t["pos"] else t["features"]["role"].upper()
            tags_t = ".".join(t["features"].get("tags") or [])
            gram_slots.append(f"{p0}[{tags_t}]" if tags_t else p0)
        gram_analysis = " + ".join(gram_slots)

        # Optional verified corpus lookup (R002/R005) — surfaces verified match without hiding rule draft
        norm_sent_key = self.g2p.normalize_bodo(raw).rstrip("।.?! ")
        verified_hit = self.verified_tm.get(norm_sent_key)

        known_cnt = sum(1 for t in analyzed if t["known"])
        coverage = round(known_cnt / len(analyzed), 3) if analyzed else 1.0

        for t_clean in analyzed:
            t_clean.pop("_alt_analyses", None)
            t_clean.pop("_orig_ref", None)

        resolved_gender: Optional[str] = None
        has_name_tok = any(t["stem"] == "मुं" for t in analyzed)
        is_eq_sent = has_name_tok or not any(
            t["features"]["role"] == "verb" and t["stem"] not in ("दं", "दङ", "दंमोन", "नङा", "नङामोन", "जा")
            for t in analyzed
        )
        if is_eq_sent:
            for t in reversed(analyzed):
                if t["features"].get("gender") in ("female", "male"):
                    resolved_gender = t["features"]["gender"]
                    break
        if resolved_gender is None:
            for t in analyzed:
                if t["features"].get("role") == "subject" and t["features"].get("gender") in ("female", "male"):
                    resolved_gender = t["features"]["gender"]
                    break

        return {
            "brx": raw,
            "en_draft": en_draft,
            "en_literal": en_literal,
            "grammatical_analysis": gram_analysis,
            "resolved_gender": resolved_gender,
            "ambiguities": ambiguities,
            "verified_match": verified_hit,
            "tokens": analyzed,
            "idioms": idioms,
            "phenomena": phenomena_set,
            "coverage": coverage,
        }

    def translate_text(self, text: str) -> Dict[str, Any]:
        """Translate one or more Bodo sentences (separated by ।, ?, !, or newlines)."""
        cleaned = text.strip()
        if not cleaned:
            return {
                "brx": "", "en_draft": "", "en_literal": "",
                "sentences": [], "idioms": [], "phenomena": [], "coverage": 1.0,
            }

        sent_results: List[Dict[str, Any]] = []
        line_drafts: List[str] = []
        line_literals: List[str] = []
        line_grams: List[str] = []
        active_gender: Optional[str] = None

        for raw_line in cleaned.splitlines():
            stripped_line = raw_line.strip()
            if not stripped_line:
                if line_drafts:
                    line_drafts.append("")
                continue
            raw_sents = [s.strip() for s in SENTENCE_END_RE.split(stripped_line) if s.strip()]
            cur_drafts: List[str] = []
            cur_lits: List[str] = []
            cur_grams: List[str] = []
            for s in raw_sents:
                sr = self.translate_sentence(s, discourse_gender=active_gender)
                sent_results.append(sr)
                if sr.get("resolved_gender"):
                    active_gender = sr["resolved_gender"]
                if sr["en_draft"]:
                    cur_drafts.append(sr["en_draft"])
                if sr["en_literal"]:
                    cur_lits.append(sr["en_literal"])
                if sr.get("grammatical_analysis"):
                    cur_grams.append(sr["grammatical_analysis"])
            line_drafts.append(" ".join(cur_drafts))
            if cur_lits:
                line_literals.append(" | ".join(cur_lits))
            if cur_grams:
                line_grams.append(" | ".join(cur_grams))

        while line_drafts and line_drafts[-1] == "":
            line_drafts.pop()

        all_idioms: List[Dict[str, Any]] = []
        all_phen: List[str] = []
        total_toks = 0
        known_toks = 0

        for sr in sent_results:
            all_idioms.extend(sr["idioms"])
            for ph in sr["phenomena"]:
                if ph not in all_phen:
                    all_phen.append(ph)
            total_toks += len(sr["tokens"])
            known_toks += sum(1 for t in sr["tokens"] if t["known"])

        all_ambig = [a for sr in sent_results for a in sr.get("ambiguities", [])]
        verified_hits = [sr["verified_match"] for sr in sent_results if sr.get("verified_match")]
        return {
            "brx": cleaned,
            "en_draft": "\n".join(line_drafts),
            "en_literal": "\n".join(line_literals),
            "grammatical_analysis": "\n".join(line_grams),
            "ambiguities": all_ambig,
            "verified_matches": verified_hits,
            "sentences": sent_results,
            "idioms": all_idioms,
            "phenomena": all_phen,
            "coverage": round(known_toks / total_toks, 3) if total_toks else 1.0,
        }
