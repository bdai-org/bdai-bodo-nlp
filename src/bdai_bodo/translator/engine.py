from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..normalize import normalize_bodo
from .en_inflect import EnglishInflector
from .mwe import MWEIndex
from .resources import MTResources


class VerifiedTMStore:
    """In-memory exact-match Translation Memory backed by parallel_brx_en.jsonl."""

    def __init__(self) -> None:
        self._by_norm: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _key(brx: str) -> str:
        return normalize_bodo(brx).rstrip("।.?! ")

    def load(self, path: Path) -> int:
        self._by_norm.clear()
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
                self.add(rec)
        return len(self._by_norm)

    def add(self, rec: Dict[str, Any]) -> None:
        brx = str(rec.get("brx") or "").strip()
        en = str(rec.get("en") or "").strip()
        if not brx or not en:
            return
        self._by_norm[self._key(brx)] = {
            "id": rec.get("id", ""),
            "brx": brx,
            "en": en,
            "quality": rec.get("quality", ""),
            "source": (rec.get("source") or {}).get("book", ""),
        }

    def get(self, brx: str) -> Optional[Dict[str, Any]]:
        return self._by_norm.get(self._key(brx))

    def __len__(self) -> int:
        return len(self._by_norm)


def build_translator_components(
    search_index: Any,
    data_dir: Path,
    verified_corpus_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble shared translator dependencies (resources, inflector, MWE index, TM)."""
    resources = MTResources.from_data_dir(data_dir)
    inflector = EnglishInflector(resources.irregular_en_verbs)
    mwe_index = MWEIndex(search_index.entries)
    tm = VerifiedTMStore()
    if verified_corpus_path is not None:
        tm.load(verified_corpus_path)
    return {
        "resources": resources,
        "inflector": inflector,
        "mwe_index": mwe_index,
        "tm": tm,
    }