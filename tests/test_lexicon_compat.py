import json
from pathlib import Path

from bdai_bodo import g2p
from bdai_bodo.lexicon import BodoLexiconIndex
from bdai_bodo.normalize import normalize_lexicon_entry, split_headword_variants


def test_split_headword_variants_single_and_multiword():
    assert split_headword_variants("आगला / आग्ला") == ("आगला", ["आगला", "आग्ला"])
    assert split_headword_variants("अद्ला मोसा / मुसा") == (
        "अद्ला मोसा",
        ["अद्ला मोसा", "अद्ला मुसा"],
    )
    assert split_headword_variants("आवा⁶") == ("आवा", ["आवा"])


def test_normalize_brx_en_lookup_entry_fields():
    raw = {
        "gloss": "rain",
        "pos": "noun",
        "r": ["okha", "okhaa"],
        "ipa": "ɔkʰa",
        "e": ["rain", "shower"],
        "senses": [
            {"gloss": "rain", "pos": "noun", "e": ["rain", "shower"]},
            {"gloss": "night", "pos": "noun", "e": ["night"]},
        ],
    }
    entry = normalize_lexicon_entry(raw, headword_key="अखा")
    assert entry is not None
    assert entry["word"] == "अखा"
    assert entry["pos"] == ["n."]
    assert entry["upos"] == ["NOUN"]
    assert entry["mt"] == "rain"
    assert len(entry["senses"]) == 2
    assert entry["senses"][0]["pos"] == "n."


def test_lexicon_loads_headword_dict_and_merges_superscripts(tmp_path: Path):
    sample = {
        "आगला / आग्ला": {
            "gloss": "formerly",
            "pos": "adverb",
            "r": ["agla"],
            "ipa": "agla",
            "e": ["formerly"],
        },
        "आवा": {
            "gloss": "plain",
            "pos": "adjective",
            "r": ["awa"],
            "ipa": "awa",
            "e": ["without design"],
        },
        "आवा⁶": {
            "gloss": "bare",
            "pos": "adjective",
            "r": ["awa"],
            "ipa": "awa",
            "e": ["open", "bare"],
        },
    }
    fp = tmp_path / "brx_en_lookup.json"
    fp.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")

    idx = BodoLexiconIndex(g2p)
    count = idx.load_path(fp)
    assert count == 2  # आवा and आवा⁶ merged cleanly
    assert "आगला" in idx.dev_exact
    assert "आग्ला" in idx.dev_exact

    awa_entry = idx.entries[idx.dev_exact["आवा"][0]]
    assert len(awa_entry["senses"]) == 2
    assert idx.search("agla")["results"][0]["entry"]["word"] == "आगला"