from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Set, Tuple

from ..normalize import normalize_bodo


def entry_is_idiom(entry: Dict[str, Any], pos_list: Iterable[str] = ()) -> bool:
    """Detect idioms across both brx_en_lookup.json ('word_type') and Bihung JSON ('pos')."""
    if entry.get("is_idiom"):
        return True
    wt = str(entry.get("word_type") or "").lower()
    if "idiom" in wt:
        return True
    return "idiom" in set(pos_list)


class MWEIndex:
    """Longest-span lookup for Bodo multi-word idioms, compound verbs, and echo words."""

    def __init__(self, entries: Iterable[Dict[str, Any]], max_tokens: int = 5) -> None:
        self.mwe_map: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        self.tail_roots: Set[str] = set()
        self.max_len: int = 1

        for entry in entries:
            forms = [str(entry.get("word") or "").strip()]
            forms.extend(str(v).strip() for v in (entry.get("variants") or []) if v)

            for raw_w in forms:
                if " " not in raw_w or "/" in raw_w:
                    continue
                toks = tuple(normalize_bodo(t) for t in raw_w.split() if t.strip())
                if 2 <= len(toks) <= max_tokens and toks not in self.mwe_map:
                    self.mwe_map[toks] = entry
                    self.tail_roots.add(toks[-1])
                    if len(toks) > self.max_len:
                        self.max_len = len(toks)

    def lookup(self, tokens: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
        return self.mwe_map.get(tokens)