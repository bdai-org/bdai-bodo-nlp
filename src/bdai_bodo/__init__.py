"""BDAI Bodo (brx) NLP Toolkit: G2P, Morphology, Lexicon, and Offline Translator."""

from .normalize import (
    normalize_bodo,
    normalize_lexicon_entry,
    normalize_pos_list,
    normalize_pos_tag,
    split_headword_variants,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "normalize_bodo",
    "normalize_lexicon_entry",
    "normalize_pos_list",
    "normalize_pos_tag",
    "split_headword_variants",
]
