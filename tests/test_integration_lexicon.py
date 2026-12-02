from pathlib import Path

import pytest

from bdai_bodo import g2p
from bdai_bodo.lexicon import BodoLexiconIndex
from bdai_bodo.translator.legacy_draft import BodoDraftTranslator

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


@pytest.fixture(scope="module")
def full_translator() -> BodoDraftTranslator:
    idx = BodoLexiconIndex(
        g2p,
        prefix_inventory=g2p.load_prefixes(DATA_DIR / "morphology" / "prefixes.json"),
        suffix_inventory=g2p.load_suffixes(DATA_DIR / "morphology" / "suffixes.json"),
    )
    skip = {"closed_class.json", "semantic_classes.json", "proper_nouns.json"}
    for fp in sorted((DATA_DIR / "lexicon").glob("*.json")):
        if fp.name not in skip:
            idx.load_path(fp)
    return BodoDraftTranslator(idx, g2p)


def test_full_lexicon_loaded(full_translator: BodoDraftTranslator):
    assert len(full_translator.index.entries) >= 10000


def test_country_and_town_rat_fable(full_translator: BodoDraftTranslator):
    fable = (
        "हादरनि एनजर आरो सोहोरनि एनजरा गुबुन-गुबुन थासारिनि मानै एन्जरनि सल' खिन्थायो। "
        "हादोरनि एन्जरा सोहोरनि एन्जरखौ बरायै बरायै बिनो जाग्रा आदार होनायसै। "
        "नाथाय, सोहोरनि एन्जरा हादोरनि एन्जरनो साबसिन आदार होगोन होनना बिखौ सोहोराव लिंबोथारनायसै। "
        "सोहोराव, बिसोरो मोनसे जोबोद बेसेन गोसा जाग्रा आदारखौ नुनो मोनदोंमोनब्लाबो "
        "बिसोर गिथावना मासे माउजिबो लोगो मोननायसै। "
        "बे सल'आ लाक्जारिनिख्रुइ गोजोननायनि गोनांथिखौ दिन्थिदों।"
    )
    out = full_translator.translate_text(fable)
    draft = out["en_draft"]

    assert out["coverage"] == 1.0
    assert "The rat of the countryside and the rat of the town tell the story of two rats of different situations." in draft
    assert "warmly welcoming the rat of the town, gave him food." in draft
    assert "will give better food to the rat of the countryside" in draft
    assert "invited him to town." in draft
    assert "although they got to see a very expensive food, they met a frightening cat too." in draft
    assert "showing the importance of contentment over luxury." in draft


def test_real_lexicon_surnames_and_intro(full_translator: BodoDraftTranslator):
    text = "आंनि मुङा अन्जय। आंनि मुङा अन्जय दैमारि। नोंनि मुङा मा? नोंनि मुङा प्रेरना बर'।"
    out = full_translator.translate_text(text)
    assert out["en_draft"] == (
        "My name is Anjay. My name is Anjay Daimary. What is your name? Your name is Prerna Boro."
    )


def test_bodo_people_and_place_genitive(full_translator: BodoDraftTranslator):
    out = full_translator.translate_text("बर'फ्रा आसामनि थागिबि सुबुं।")
    assert out["en_draft"] == "Bodos are the indigenous people of Assam."


def test_celestial_directions_and_negative_npi_question(full_translator: BodoDraftTranslator):
    assert full_translator.translate_text("साना सान्जाहा ओंखारो।")["en_draft"] == "The sun rises in the east."
    assert full_translator.translate_text("सान्जाहा सान ओंखारो।")["en_draft"] == "The sun rises in the east."
    assert (
        full_translator.translate_text("आं बेनि सोमोनदै जेबो मिथिया?")["en_draft"]
        == "Do I not know anything about this?"
    )
    assert (
        full_translator.translate_text("आं बेनि सोमोनदै जेबो मिथिया।")["en_draft"]
        == "I do not know anything about this."
    )


def test_gender_pronouns_line_breaks_grades_and_college(full_translator: BodoDraftTranslator):
    sample = "\n".join([
        "बियो नोंखौ मोजां मोनो।",
        "बिनि मुङा सिता।",
        "बिनि मुङा राम।",
        "सिताया थाखो बायाव फरायो।",
        "रामा कलेजाव फरायो।",
        "रामा क'लेजाव फरायो।",
        "रामा कलेजआव फरायो।",
        "सिताया सासे मोजां फरायसा।",
    ])
    out = full_translator.translate_text(sample)
    expected = "\n".join([
        "He loves you.",
        "Her name is Sita.",
        "His name is Ram.",
        "Sita studies in class five.",
        "Ram studies in college.",
        "Ram studies in college.",
        "Ram studies in college.",
        "Sita is a good student.",
    ])
    assert out["en_draft"] == expected

    # Discourse gender carryover across lines
    story = "बिनि मुङा सिता।\nबियो नोंखौ मोजां मोनो।"
    assert full_translator.translate_text(story)["en_draft"] == "Her name is Sita.\nShe loves you."

def test_reflexive_pronouns_and_default_gender(full_translator: BodoDraftTranslator):
    sample = "\n".join([
        "रांखौ बिनो हो।",
        "आइया गावनि थाखाय सि गांसे बायदोंमोन।",
        "आइआ गावनि थाखाय सि गांसे बायदोंमोन।",
        "आइया आफानि थाखाय सि गांसे बायदोंमोन।",
    ])
    out = full_translator.translate_text(sample)
    expected = "\n".join([
        "Give him money.",
        "Mother was buying a cloth for herself.",
        "Mother was buying a cloth for herself.",
        "Mother was buying a cloth for my father.",
    ])
    assert out["en_draft"] == expected

    # Female discourse carryover turns बिनो into "her"
    ctx_female = "बिनि मुङा सिता।\nरांखौ बिनो हो।"
    assert full_translator.translate_text(ctx_female)["en_draft"] == "Her name is Sita.\nGive her money."

    # Male & plural reflexives
    assert (
        full_translator.translate_text("रामा गावनि थाखाय सि गांसे बायदोंमोन।")["en_draft"]
        == "Ram was buying a cloth for himself."
    )
    assert (
        full_translator.translate_text("बिसोरो गावनि थाखाय सि गांसे बायदोंमोन।")["en_draft"]
        == "They were buying a cloth for themselves."
    )

def test_emphatic_reflexive_temporal_gerund_and_moral_clauses(full_translator: BodoDraftTranslator):
    sample = "\n".join([
        "बिसोर गावनो मोजां नङा।",
        "गुबुनखौ मोजां खालामनायनि सिगां गावखौ मोजां खालामग्रोनांगौ।",
        "गुबुनखौ मोजां खालामनायनि सिगां गाव मोजां जाग्रो।",
        "मालायखौ मोजां खालामनायनि सिगां गाव मोजां जाग्रो।",
        "दस्राखौ मोजां खालामनायनि सिगां गाव मोजां जाग्रो।",
        "सोरखौबा मोजां खालामनायनि सिगां गाव मोजां मोजां जाग्रो।",
    ])
    out = full_translator.translate_text(sample)
    expected = "\n".join([
        "They themselves are not good.",
        "Before making others good, you should make yourself good first.",
        "Before making others good, become good yourself first.",
        "Before making others good, become good yourself first.",
        "Before making others good, become good yourself first.",
        "Before making someone good, become very good yourself first.",
    ])
    assert out["en_draft"] == expected

def test_phone_idioms_accidental_aspect_and_reciprocal_love(full_translator: BodoDraftTranslator):
    sample = "\n".join([
        "गुमैनो फन हरनाया सोरनोबा थुफ्लांनानै रं नामबारजोंसो गोसो थोलायबाय।",
        "गुमैनो फन हरनाया सोरनोबा थुफ्लांनानै रं नामबारजोंसो गोसो थोज्लायबाय।",
        "गुमैनो फन हरनाया सोरनोबा थुफ्लांनानै रं नम्बरजोंसो गोसो थोलायबाय।",
        "गुमैनो फन हरनाया सोरजोंबा थुफ्लांनानै रं नम्बरजोंसो गोसो थोज्लायबाय।",
    ])
    out = full_translator.translate_text(sample)
    expected = "\n".join([
        "Calling brother-in-law, accidentally dialing someone, have fallen in love with each other through a wrong number.",
        "Calling brother-in-law, accidentally dialing someone, have fallen in love with each other through a wrong number.",
        "Calling brother-in-law, accidentally dialing someone, have fallen in love with each other through a wrong number.",
        "Calling brother-in-law, accidentally dialing with someone, have fallen in love with each other through a wrong number.",
    ])
    assert out["en_draft"] == expected


def test_love_vs_like_distinction(full_translator: BodoDraftTranslator):
    assert full_translator.translate_text("आं नोंखौ मोजां मोनो।")["en_draft"] == "I love you."
    assert full_translator.translate_text("आं नोंखौ फसायो।")["en_draft"] == "I like you."

def test_degree_adverb_jobor_and_ai_ay_glide_variants(full_translator: BodoDraftTranslator):
    sample = "\n".join([
        "नोंनि आखाइया जोबोर गेदेर।",
        "नोंनि आखाइआ जोबोर गिदिर।",
        "नोंनि आखाया जोबोर गेदेर।",
        "नोंनि आखाया जोबोर गिदिर।",
    ])
    out = full_translator.translate_text(sample)
    expected = "\n".join([
        "Your hand is very big.",
        "Your hand is very large.",
        "Your hand is very big.",
        "Your hand is very large.",
    ])
    assert out["en_draft"] == expected
