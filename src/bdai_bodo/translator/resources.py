from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Tuple

from ..normalize import normalize_bodo

EDIBLE_GLOSS_RE = re.compile(
    r"\b(apple|mango|banana|orange|grape|guava|papaya|pineapple|fruit|rice|bread|roti|"
    r"meat|pork|chicken|beef|mutton|fish|egg|curry|vegetable|potato|food|meal|dish|"
    r"cake|sweet|snack|biscuit|milk|curd|yogurt|tea|medicine|grass|herb)\b",
    re.IGNORECASE,
)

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

PRONOMINAL_DATIVE_EN: Dict[str, str] = {
    "to me": "me",
    "to us": "us",
    "to you": "you",
    "to him/her": "him/her",
    "to them": "them",
}

DATIVE_TO_NOM_PRON: Dict[str, str] = {
    "to me": "I",
    "to us": "we",
    "to you": "you",
    "to him/her": "he/she",
    "to them": "they",
}

EXISTING_DETERMINER_STARTS: Tuple[str, ...] = (
    "the ", "a ", "an ", "this ", "that ", "these ", "those ",
    "my ", "your ", "his ", "her ", "his/her ", "our ", "their ", "its ",
    "one ", "two ", "three ", "four ", "five ", "six ", "seven ", "eight ", "nine ", "ten ",
    "every ", "some ", "any ", "no ", "all ", "many ", "much ", "whose ", "which ", "what ", "how ",
)


@dataclass(frozen=True)
class MTResources:
    pronouns: Dict[str, Dict[str, Any]]
    wh_words: Dict[str, Tuple[str, str]]
    numerals: Dict[str, str]
    function_words: Dict[str, Tuple[str, str]]
    classifier_noun_hints: Dict[str, str]
    clause_splitters: FrozenSet[str]
    trailing_q_particles: FrozenSet[str]
    trailing_vocative_particles: FrozenSet[str]
    quotative_markers: FrozenSet[str]

    past_time_words: FrozenSet[str]
    edible_objects: FrozenSet[str]
    inanimate_classifiers: FrozenSet[str]
    article_classifiers: FrozenSet[str]
    currency_nouns: FrozenSet[str]
    ditransitive_stems: FrozenSet[str]
    dative_subject_verbs: FrozenSet[str]
    more_modifier_verbs: FrozenSet[str]
    agentive_transitive_verbs: FrozenSet[str]
    animate_nouns: FrozenSet[str]
    inanimate_nouns: FrozenSet[str]
    geography_cues: FrozenSet[str]
    pass_route_cues: FrozenSet[str]
    core_glide_verbs: FrozenSet[str]
    fruit_plant_cues: FrozenSet[str]
    homonym_pos_fallback: Dict[str, Dict[str, str]]
    no_the_nouns: FrozenSet[str]
    en_prep_object_verbs: Dict[str, str]
    en_adj_inf_preps: Dict[str, str]
    polysemous_words: Dict[str, List[str]]

    irregular_en_verbs: Dict[str, Tuple[str, str, str, str]]

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> "MTResources":
        cc = json.loads((data_dir / "lexicon" / "closed_class.json").read_text(encoding="utf-8-sig"))
        sc = json.loads((data_dir / "lexicon" / "semantic_classes.json").read_text(encoding="utf-8-sig"))
        ev = json.loads((data_dir / "grammar" / "en_irregular_verbs.json").read_text(encoding="utf-8-sig"))

        def fset(raw: List[str], norm: bool = True) -> FrozenSet[str]:
            return frozenset(normalize_bodo(x) if norm else x for x in raw)

        return cls(
            pronouns={normalize_bodo(k): v for k, v in cc["pronouns"].items()},
            wh_words={
                normalize_bodo(k): (v["en"], v["wh_kind"])
                for k, v in cc["wh_words"].items()
            },
            numerals={normalize_bodo(k): v for k, v in cc["numerals"].items()},
            function_words={
                normalize_bodo(k): (v["pos"], v["gloss"])
                for k, v in cc["function_words"].items()
            },
            classifier_noun_hints={normalize_bodo(k): v for k, v in cc["classifier_noun_hints"].items()},
            clause_splitters=fset(cc["clause_splitters"]),
            trailing_q_particles=fset(cc["trailing_q_particles"]),
            trailing_vocative_particles=fset(cc["trailing_vocative_particles"]),
            quotative_markers=fset(cc["quotative_markers"]),
            past_time_words=fset(sc["past_time_words"]),
            edible_objects=fset(sc["edible_objects"]),
            inanimate_classifiers=fset(sc["inanimate_classifiers"]),
            article_classifiers=fset(sc["article_classifiers"]),
            currency_nouns=fset(sc["currency_nouns"]),
            ditransitive_stems=fset(sc["ditransitive_stems"]),
            dative_subject_verbs=fset(sc["dative_subject_verbs"]),
            more_modifier_verbs=fset(sc["more_modifier_verbs"]),
            agentive_transitive_verbs=fset(sc["agentive_transitive_verbs"]),
            animate_nouns=fset(sc["animate_nouns"]),
            inanimate_nouns=fset(sc["inanimate_nouns"]),
            geography_cues=fset(sc["geography_cues"]),
            pass_route_cues=fset(sc["pass_route_cues"]),
            core_glide_verbs=fset(sc["core_glide_verbs"]),
            fruit_plant_cues=fset(sc["fruit_plant_cues"]),
            homonym_pos_fallback={normalize_bodo(k): v for k, v in sc["homonym_pos_fallback"].items()},
            no_the_nouns=fset(sc["no_the_nouns"], norm=False),
            en_prep_object_verbs={normalize_bodo(k): v for k, v in sc["en_prep_object_verbs"].items()},
            en_adj_inf_preps=dict(sc["en_adj_inf_preps"]),
            polysemous_words={normalize_bodo(k): list(v) for k, v in sc["polysemous_words"].items()},
            irregular_en_verbs={k: tuple(v) for k, v in ev["irregular_verbs"].items()},
        )