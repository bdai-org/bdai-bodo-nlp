"""Rule-based Bodo (brx) -> English (en) translation pipeline components."""

from .en_inflect import (
    EnglishInflector,
    add_definite_the,
    indefinite_article_for,
    pluralize_en_noun,
)
from .engine import VerifiedTMStore, build_translator_components
from .mwe import MWEIndex, entry_is_idiom
from .resources import MTResources

__all__ = [
    "EnglishInflector",
    "MWEIndex",
    "MTResources",
    "VerifiedTMStore",
    "add_definite_the",
    "build_translator_components",
    "entry_is_idiom",
    "indefinite_article_for",
    "pluralize_en_noun",
]
