import pytest

from bdai_bodo import g2p
from bdai_bodo.lexicon import BodoLexiconIndex
from bdai_bodo.translator.legacy_draft import BodoDraftTranslator


@pytest.fixture(scope="module")
def translator() -> BodoDraftTranslator:
    """Build a self-contained translator fixture using built-in + minimal homograph entries."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    idx = BodoLexiconIndex(
        g2p,
        prefix_inventory=g2p.load_prefixes(root / 'data/morphology/prefixes.json'),
        suffix_inventory=g2p.load_suffixes(root / 'data/morphology/suffixes.json'),
    )
    mini_lexicon = {
        "गुदुं": {
            "gloss": "hot",
            "pos": "adjective",
            "r": ["gudung"],
            "ipa": "guduŋ",
            "e": ["hot"],
            "senses": [
                {"gloss": "hot", "pos": "adjective", "e": ["hot"]},
                {"gloss": "hole", "pos": "noun", "e": ["hole"]},
            ],
        },
        "गब्लं": {
            "gloss": "hollow",
            "pos": "adjective",
            "r": ["goblong"],
            "ipa": "gɔblɔŋ",
            "e": ["hollow"],
            "senses": [
                {"gloss": "hollow", "pos": "adjective", "e": ["hollow"]},
                {"gloss": "hole", "pos": "noun", "e": ["hole"]},
            ],
        },
        "गरं": {
            "gloss": "hole",
            "pos": "noun",
            "r": ["gorong"],
            "ipa": "gɔrɔŋ",
            "e": ["hole", "gorge", "mountain pass"],
        },
        "हाजो": {"gloss": "mountain", "pos": "noun", "r": ["hajw"], "ipa": "hazɯ", "e": ["mountain"]},
        "ना": {"gloss": "fish", "pos": "noun", "r": ["na"], "ipa": "na", "e": ["fish"]},
        "फिथाइ": {"gloss": "fruit", "pos": "noun", "r": ["phithai"], "ipa": "pʰitʰai", "e": ["fruit"]},
        "सिफा": {"gloss": "broom", "pos": "noun", "r": ["sipha"], "ipa": "sipʰa", "e": ["broom"]},
        "सिफाय": {"gloss": "break", "pos": "verb", "r": ["siphai"], "ipa": "sipʰai", "e": ["to break"]},
        "हर": {"gloss": "send", "pos": "verb", "r": ["hor"], "ipa": "hɔr", "e": ["to send", "to give"]},
        "आखाइ हो": {
            "gloss": "begin",
            "pos": "verb",
            "r": ["akhai hw"],
            "ipa": "akʰai hɯ",
            "e": ["to begin a task"],
            "word_type": "phrase and idiom",
        },
    }
    for hw, val in mini_lexicon.items():
        idx.add_entry(val, headword_key=hw)
    idx._rebuild_sorted_keys()
    return BodoDraftTranslator(idx, g2p)


@pytest.mark.parametrize(
    "brx, expected_substrings",
    [
        # 1. Basic SOV -> SVO & Tenses
        ("आं ओंखाम जायो।", ["I", "eat", "rice"]),
        ("आं ओंखाम जाखांबाय।", ["I", "have", "already", "eaten", "rice"]),
        ("बिसोर गाबोन थांगोन।", ["They", "will", "go", "tomorrow"]),
        ("मैया बियो थांबाय।", ["He", "went", "yesterday"]),

        # 2. Negation & Negative Imperative
        ("नों ओंखाम जायाखै नामा?", ["Have", "you", "not yet", "eaten", "rice"]),
        ("दा गाब।", ["Do not", "cry"]),

        # 3. Passive Voice & Instrumental Agent
        ("नोंजों बिजाबा फरायजादोंमोन।", ["book", "was", "being", "read", "by you"]),

        # 4. Zero-Copula & Inanimate Disambiguation
        ("बियो सासे फोरोंगिरि।", ["He", "is", "a teacher"]),
        ("बियो बारसे समायना बिबार।", ["This", "is", "a beautiful flower"]),
        ("नोंनि न'आ गब्लं।", ["Your house", "is", "hollow"]),
        ("नोंनि न'आव गुदुं दं।", ["There", "is", "a hole", "in your house"]),

        # 5. WH-Questions & Prospective -नो
        ("नोंनि मुङा मा?", ["What", "is", "your name"]),
        ("नों बहा थांनो?", ["Where", "will", "you", "go"]),
        ("समा बेसे जाखो?", ["What time is it"]),
        ("सोर फैदों?", ["Who", "is coming"]),

        # 6. Dative Subject (Experiencer) & -बाव ("more")
        ("आंनो दै नांगौ।", ["I", "need", "water"]),
        ("नोंनो ओंख्रि नांबावगौ नामा?", ["Do", "you", "need", "more curry"]),

        # 7. Case Scrambling (NOM subject wins over leading DAT)
        ("आबैनो आबौवा ओंखाम संदों।", ["Grandfather", "is cooking", "rice", "to grandmother"]),

        # 8. Weather Expression & Causative
        ("अखा हादों।", ["It", "is raining"]),
        ("बियो आंखौ थांहोबाय।", ["He", "let me go"]),

        # 9. Modals (-नो हायो / -नाय नङा)
        ("आं इंराजि फरायनो हायो।", ["I", "can", "read", "English"]),
        ("आं थांनाय नङा।", ["I", "will not", "go"]),

        # 10. Homograph & Domain Disambiguation
        ("नाया दैयाव थायो।", ["The fish", "lives", "in water"]),
        ("बिफाङा फिथाइ थायो।", ["The tree", "bears", "fruit"]),
        ("हाजोनि गरंजों थां।", ["pass"]),

        # 11. Conditionals, Narration & Tag Questions
        ("बियो फैमोनब्ला आं थांगौमोन।", ["If", "had", "come", "would", "have", "gone"]),
        ("बियो आं गाबोन थांगोन होननानै बुंबाय।", ["said", "that"]),
        ("बियो मोजां, नङा ना?", ["isn't he?"]),

        # 12. Currency Compounds & Numerals
        ("आंनो सेरां हर।", ["Give", "me", "one rupee"]),
        # 13. Proper Nouns, Gazetteer & OOV Transliteration
        ("आंनि मुङा अन्जय।", ["My name is Anjay."]),
        ("आंनि मुङा अन्जय दैमारि।", ["My name is Anjay Daimary."]),
        ("आंनि मुङा प्रिया।", ["My name is Priya."]),
        ("आं बिस्वजितखौ नुदों।", ["I", "Biswajit"]),
        ("बियो गुवाहाटीयाव थांदों।", ["to Guwahati"]),
        ("अन्जय दैमारिया फैदों।", ["Anjay Daimary", "is coming"]),
        ("नोंनि मुङा प्रेरना बर'।", ["Your name is Prerna Boro."]),
        ("प्रेरना बर'आ फैदों।", ["Prerna Boro is coming."]),
        ("आं प्रेरना बर'खौ नुदों।", ["I am seeing Prerna Boro."]),
        # 14. English Genitive Rules (Saxon 's vs Analytic of)
        ("आं अन्जयनि बिजाबखौ फरायदों।", ["Anjay's book"]),
        ("फोरोंगिरिनि बिजाबा मोजां।", ["teacher's book"]),
        ("नोंनि न'नि गुदुङा गिदिर।", ["the hole of your house is big."]),
        # 15. Default Gendered Pronouns & Reflexives (गाव)
        ("रांखौ बिनो हो।", ["Give him money."]),
        ("आइया गावनि थाखाय बिजाब लादों।", ["Mother", "for herself"]),
        ("रामा गावखौ अनो।", ["Ram loves himself."]),
        ("बिसोरो गावनि थाखाय बिजाब लादों।", ["They", "for themselves"]),
        ("आं गावनि थाखाय बिजाब लादों।", ["I", "for myself"]),
        ("जों गावनि थाखाय बिजाब लादों।", ["We", "for ourselves"]),
        ("नों गावनि थाखाय बिजाब लादों।", ["You", "for yourself"]),
        ("आइया गावनि बिजाबखौ फरायदों।", ["Mother is reading her own book."]),
    ],
)
def test_golden_translations(translator: BodoDraftTranslator, brx: str, expected_substrings: list[str]):
    out = translator.translate_text(brx)
    draft_low = out["en_draft"].lower()
    for sub in expected_substrings:
        assert sub.lower() in draft_low, f"Input: {brx!r} -> Got: {out['en_draft']!r} (missing {sub!r})"


def test_isolated_polysemous_word_flags_ambiguity(translator: BodoDraftTranslator):
    out = translator.translate_text("जा")
    assert out["ambiguities"]
    assert "lexical_ambiguity" in out["phenomena"]
    assert "ambiguous" in out["en_draft"].lower()


def test_isolated_morphological_homograph_flags_ambiguity(translator: BodoDraftTranslator):
    out = translator.translate_text("सिफाया")
    assert out["ambiguities"]
    assert "morphological_homograph" in out["phenomena"]