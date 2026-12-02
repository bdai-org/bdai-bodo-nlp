from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from .normalize import normalize_bodo, normalize_lexicon_entry


def _iter_prefix_matches(sorted_keys: Sequence[str], prefix: str, max_scan: int = 200) -> List[str]:
    """Return sorted keys starting with `prefix` (excluding exact match) in O(log N + k)."""
    if not prefix or not sorted_keys:
        return []
    start = bisect_left(sorted_keys, prefix)
    out: List[str] = []
    for k in sorted_keys[start : start + max_scan]:
        if not k.startswith(prefix):
            break
        if k != prefix:
            out.append(k)
    return out


class BodoLexiconIndex:
    """Drop-in replacement for BihungSearchIndex supporting brx_en_lookup.json & Bihung JSON."""

    def __init__(
        self,
        g2p_module: Any,
        lexicon: Optional[Dict[str, Any]] = None,
        suffix_inventory: Optional[Any] = None,
        prefix_inventory: Optional[Any] = None,
    ) -> None:
        self.g2p = g2p_module
        self.lexicon = lexicon or {}
        self.suffix_inventory = suffix_inventory or g2p_module.get_default_suffix_inventory()
        self.prefix_inventory = prefix_inventory or g2p_module.get_default_prefix_inventory()

        self.entries: List[Dict[str, Any]] = []
        self.dev_exact: Dict[str, List[int]] = defaultdict(list)
        self.dev_compact: Dict[str, List[int]] = defaultdict(list)
        self.roman_exact: Dict[str, List[int]] = defaultdict(list)
        self.roman_strict: Dict[str, List[int]] = defaultdict(list)
        self.roman_compact: Dict[str, List[int]] = defaultdict(list)
        self.roman_loose: Dict[str, List[int]] = defaultdict(list)
        self.loose_compact: Dict[str, List[int]] = defaultdict(list)

        self._dev_keys: List[str] = []
        self._dev_compact_keys: List[str] = []
        self._strict_keys: List[str] = []
        self._compact_keys: List[str] = []
        self._loose_keys: List[str] = []
        self._loose_compact_keys: List[str] = []

        # Precompute sorted Roman affix tables once (instead of rebuilding per query)
        self._roman_suffix_pairs: List[Tuple[str, Dict[str, Any]]] = self._build_roman_affix_pairs(
            self.suffix_inventory.records
        )
        self._roman_prefix_pairs: List[Tuple[str, Dict[str, Any]]] = self._build_roman_affix_pairs(
            self.prefix_inventory.records
        )

    def _build_roman_affix_pairs(
        self, records: Sequence[Dict[str, Any]]
    ) -> List[Tuple[str, Dict[str, Any]]]:
        pairs: List[Tuple[str, Dict[str, Any]]] = []
        for rec in records:
            for rv in rec.get("r", []):
                nr = self.g2p.normalize_bodo_roman(rv)
                if len(nr) >= 2:
                    pairs.append((nr, rec))
        pairs.sort(key=lambda x: len(x[0]), reverse=True)
        return pairs

    @staticmethod
    def _compact(text: str) -> str:
        return re.sub(r"[\s-]+", "", text)

    @staticmethod
    def _is_affix_inventory_file(fp: Path) -> bool:
        low = fp.name.lower()
        return ("prefix" in low or "suffix" in low) and low.endswith(".json")

    def _merge_or_append_entry(self, entry: Dict[str, Any]) -> int:
        """Merge duplicate normalized headwords (e.g. 'आवा' + 'आवा⁶') into combined senses."""
        word = entry["word"]
        existing_idxs = self.dev_exact.get(word)
        if existing_idxs and entry.get("source") == self.entries[existing_idxs[0]].get("source"):
            target = self.entries[existing_idxs[0]]
            # Promote existing single-sense entry into senses list before merging
            if "senses" not in target:
                target["senses"] = [{
                    "gloss": target.get("mt", ""),
                    "pos": target["pos"][0] if target.get("pos") else "",
                    "upos": target["upos"][0] if target.get("upos") else "",
                    "e": list(target.get("e", [])),
                }]
            incoming_senses = entry.get("senses") or [{
                "gloss": entry.get("mt", ""),
                "pos": entry["pos"][0] if entry.get("pos") else "",
                "upos": entry["upos"][0] if entry.get("upos") else "",
                "e": list(entry.get("e", [])),
            }]
            existing_sigs = {
                (s.get("gloss", "").lower(), s.get("pos", "")) for s in target["senses"]
            }
            for sn in incoming_senses:
                sig = (sn.get("gloss", "").lower(), sn.get("pos", ""))
                if sig not in existing_sigs:
                    target["senses"].append(sn)
                    existing_sigs.add(sig)
            for p in entry.get("pos", []):
                if p not in target["pos"]:
                    target["pos"].append(p)
            for u in entry.get("upos", []):
                if u not in target["upos"]:
                    target["upos"].append(u)
            for e_def in entry.get("e", []):
                if e_def not in target["e"]:
                    target["e"].append(e_def)
            return existing_idxs[0]

        idx = len(self.entries)
        self.entries.append(entry)
        return idx

    def add_entry(
        self,
        raw_entry: Dict[str, Any],
        headword_key: Optional[str] = None,
        source_name: str = "",
    ) -> None:
        entry = normalize_lexicon_entry(raw_entry, headword_key=headword_key, source_name=source_name)
        if entry is None:
            return

        is_new = entry["word"] not in self.dev_exact or (
            entry.get("source") != self.entries[self.dev_exact[entry["word"]][0]].get("source")
        )
        idx = self._merge_or_append_entry(entry)
        if not is_new:
            return

        # Index primary headword + every variant (e.g. 'आगला' AND 'आग्ला')
        all_forms = [entry["word"]] + list(entry.get("variants", []))
        for form in all_forms:
            if idx not in self.dev_exact[form]:
                self.dev_exact[form].append(idx)
            dev_c = self._compact(form)
            if dev_c and idx not in self.dev_compact[dev_c]:
                self.dev_compact[dev_c].append(idx)

        # Index stored + generated Roman variants
        candidates: Set[str] = set(entry.get("r", []))
        for form in all_forms:
            for gen_r in self.g2p.bodo_text_to_roman_variants(
                form,
                lexicon=self.lexicon,
                profiles=("standard", "phonetic"),
                include_z_variant=True,
                suffix_inventory=self.suffix_inventory,
                prefix_inventory=self.prefix_inventory,
            ):
                candidates.add(gen_r)

        seen_strict: Set[str] = set()
        seen_compact: Set[str] = set()
        seen_loose: Set[str] = set()
        seen_loose_c: Set[str] = set()

        for r in candidates:
            low = r.lower().strip()
            if low:
                self.roman_exact[low].append(idx)

            sk = self.g2p.normalize_bodo_roman(r)
            if sk:
                if sk not in seen_strict:
                    seen_strict.add(sk)
                    self.roman_strict[sk].append(idx)
                sk_c = self._compact(sk)
                if sk_c and sk_c not in seen_compact:
                    seen_compact.add(sk_c)
                    self.roman_compact[sk_c].append(idx)

            lk = self.g2p.roman_to_loose_key(r)
            if lk:
                if lk not in seen_loose:
                    seen_loose.add(lk)
                    self.roman_loose[lk].append(idx)
                lk_c = self._compact(lk)
                if lk_c and lk_c not in seen_loose_c:
                    seen_loose_c.add(lk_c)
                    self.loose_compact[lk_c].append(idx)

    def load_path(self, path: Union[str, Path]) -> int:
        p = Path(path)
        files = [p] if p.is_file() else [
            fp for fp in sorted(p.glob("*.json"))
            if not self._is_affix_inventory_file(fp)
        ]

        for fp in files:
            with fp.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)

            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        self.add_entry(item, source_name=fp.stem)
            elif isinstance(data, dict):
                # Format A: Wrapper dict {"entries": [...]} / {"words": [...]} / {"data": [...]}
                wrapped = None
                for key in ("entries", "words", "data"):
                    if isinstance(data.get(key), list):
                        wrapped = data[key]
                        break

                if wrapped is not None:
                    for item in wrapped:
                        if isinstance(item, dict):
                            self.add_entry(item, source_name=fp.stem)
                else:
                    # Format B: Headword-keyed lookup dict (brx_en_lookup.json)
                    for headword, val in data.items():
                        if headword.startswith("_") or headword == "meta":
                            continue
                        if isinstance(val, dict):
                            self.add_entry(val, headword_key=headword, source_name=fp.stem)

        self._rebuild_sorted_keys()
        return len(self.entries)

    def _rebuild_sorted_keys(self) -> None:
        self._dev_keys = sorted(self.dev_exact.keys())
        self._dev_compact_keys = sorted(self.dev_compact.keys())
        self._strict_keys = sorted(self.roman_strict.keys())
        self._compact_keys = sorted(self.roman_compact.keys())
        self._loose_keys = sorted(self.roman_loose.keys())
        self._loose_compact_keys = sorted(self.loose_compact.keys())

    def decompose(self, word: str, max_results: int = 3) -> List[Dict[str, Any]]:
        raw = word.strip()
        if not raw:
            return []
        if not re.search(r"[\u0900-\u097F]", raw):
            raw = self.g2p.bodo_roman_to_devanagari(raw)
        return self.g2p.decompose_bodo_word(
            raw,
            known_roots=self.dev_exact,
            suffix_inventory=self.suffix_inventory,
            prefix_inventory=self.prefix_inventory,
            max_results=max_results,
        )

    def _decompose_roman_fallback(self, q_strict: str) -> List[Tuple[List[int], Dict[str, Any]]]:
        if not q_strict or " " in q_strict:
            return []

        hits: List[Tuple[List[int], Dict[str, Any]]] = []
        seen_stems: Set[str] = set()

        for rsuf, rec in self._roman_suffix_pairs:
            if len(q_strict) <= len(rsuf) + 1 or not q_strict.endswith(rsuf):
                continue
            rstem = q_strict[: -len(rsuf)]
            if rstem in seen_stems:
                continue
            idxs = (
                self.roman_strict.get(rstem, [])
                or self.roman_loose.get(self.g2p.roman_to_loose_key(rstem), [])
            )
            if not idxs:
                continue
            seen_stems.add(rstem)
            stem_word = self.entries[idxs[0]]["word"]
            suf_summary = self.suffix_inventory.summarize_surface(rec.get("suffix", ""))
            hits.append((
                idxs,
                {
                    "word": q_strict,
                    "stem": stem_word,
                    "stem_found": True,
                    "stem_ipa": self.g2p.bodo_word_to_ipa(
                        stem_word,
                        suffix_inventory=self.suffix_inventory,
                        prefix_inventory=self.prefix_inventory,
                    ),
                    "stem_r": self.g2p.bodo_text_to_roman_variants(
                        stem_word,
                        suffix_inventory=self.suffix_inventory,
                        prefix_inventory=self.prefix_inventory,
                    ),
                    "prefixes": [],
                    "suffixes": [suf_summary],
                    "formula": f"{stem_word} + {suf_summary['suffix']}",
                },
            ))
            if len(hits) >= 3:
                return hits

        for rpref, rec in self._roman_prefix_pairs:
            if len(q_strict) <= len(rpref) + 1 or not q_strict.startswith(rpref):
                continue
            rstem = q_strict[len(rpref) :]
            if rstem in seen_stems:
                continue
            idxs = (
                self.roman_strict.get(rstem, [])
                or self.roman_loose.get(self.g2p.roman_to_loose_key(rstem), [])
            )
            if not idxs:
                continue
            stem_word = self.entries[idxs[0]]["word"]
            cat = rec.get("category")
            if cat == "numeral_definitive" and not (
                stem_word in self.g2p.BODO_CARDINAL_NUMERALS
                or self.g2p.is_bodo_numeral(stem_word)
            ):
                continue
            seen_stems.add(rstem)
            pref_summary = self.prefix_inventory.summarize_surface(
                rec.get("prefix", ""), preferred_category=cat
            )
            hits.append((
                idxs,
                {
                    "word": q_strict,
                    "stem": stem_word,
                    "stem_found": True,
                    "stem_ipa": self.g2p.bodo_word_to_ipa(
                        stem_word,
                        suffix_inventory=self.suffix_inventory,
                        prefix_inventory=self.prefix_inventory,
                    ),
                    "stem_r": self.g2p.bodo_text_to_roman_variants(
                        stem_word,
                        suffix_inventory=self.suffix_inventory,
                        prefix_inventory=self.prefix_inventory,
                    ),
                    "prefixes": [pref_summary],
                    "suffixes": [],
                    "formula": f"{pref_summary['prefix']} + {stem_word}",
                },
            ))
            if len(hits) >= 3:
                break

        return hits

    @staticmethod
    def _decomp_match_type(d: Dict[str, Any]) -> str:
        has_p = bool(d.get("prefixes"))
        has_s = bool(d.get("suffixes"))
        if has_p and has_s:
            return "affix_decomposed"
        if has_p:
            return "prefix_decomposed"
        return "suffix_decomposed"

    def search(self, query: str, limit: int = 10, max_dist: int = 2) -> Dict[str, Any]:
        raw_q = query.strip()
        if not raw_q:
            return {"query": raw_q, "devanagari_guess": "", "morphology": [], "results": []}

        is_devanagari = bool(re.search(r"[\u0900-\u097F]", raw_q))
        best_scores: Dict[int, Tuple[int, str]] = {}
        decomp_by_idx: Dict[int, Dict[str, Any]] = {}
        morphology: List[Dict[str, Any]] = []

        def record(
            indices: Sequence[int],
            score: int,
            match_type: str,
            decomp: Optional[Dict[str, Any]] = None,
        ) -> None:
            for i in indices:
                if i not in best_scores or score > best_scores[i][0]:
                    best_scores[i] = (score, match_type)
                    if decomp is not None:
                        decomp_by_idx[i] = decomp
                    elif i in decomp_by_idx and score > 89:
                        decomp_by_idx.pop(i, None)

        dev_guess = ""
        if is_devanagari:
            norm_dev = normalize_bodo(raw_q)
            norm_dev_c = self._compact(norm_dev)
            dev_guess = norm_dev

            record(self.dev_exact.get(norm_dev, []), 100, "exact_devanagari")
            if norm_dev_c:
                record(self.dev_compact.get(norm_dev_c, []), 95, "exact_devanagari")

            if " " not in norm_dev:
                decomps = self.g2p.decompose_bodo_word(
                    norm_dev,
                    known_roots=self.dev_exact,
                    suffix_inventory=self.suffix_inventory,
                    prefix_inventory=self.prefix_inventory,
                    max_results=3,
                )
                morphology = decomps
                for d in decomps:
                    if d["stem_found"]:
                        record(self.dev_exact.get(d["stem"], []), 89, self._decomp_match_type(d), decomp=d)

            for k in _iter_prefix_matches(self._dev_keys, norm_dev):
                record(self.dev_exact[k], 86, "prefix_devanagari")
            if norm_dev_c:
                for k in _iter_prefix_matches(self._dev_compact_keys, norm_dev_c):
                    record(self.dev_compact[k], 84, "prefix_devanagari")
        else:
            q_low = raw_q.lower()
            q_strict = self.g2p.normalize_bodo_roman(raw_q)
            q_strict_c = self._compact(q_strict)
            q_loose = self.g2p.roman_to_loose_key(raw_q)
            q_loose_c = self._compact(q_loose)
            dev_guess = normalize_bodo(self.g2p.bodo_roman_to_devanagari(raw_q))
            dev_guess_c = self._compact(dev_guess)

            record(self.roman_exact.get(q_low, []), 100, "exact_roman")
            if q_strict:
                record(self.roman_strict.get(q_strict, []), 96, "normalized_roman")
            if q_strict_c:
                record(self.roman_compact.get(q_strict_c, []), 95, "normalized_roman")
            if dev_guess:
                record(self.dev_exact.get(dev_guess, []), 94, "transliterated_exact")
            if dev_guess_c:
                record(self.dev_compact.get(dev_guess_c, []), 92, "transliterated_exact")
            if q_loose:
                record(self.roman_loose.get(q_loose, []), 88, "phonetic_match")
            if q_loose_c:
                record(self.loose_compact.get(q_loose_c, []), 87, "phonetic_match")

            if dev_guess and " " not in dev_guess:
                decomps = self.g2p.decompose_bodo_word(
                    dev_guess,
                    known_roots=self.dev_exact,
                    suffix_inventory=self.suffix_inventory,
                    prefix_inventory=self.prefix_inventory,
                    max_results=3,
                )
                for d in decomps:
                    if d["stem_found"]:
                        morphology.append(d)
                        record(self.dev_exact.get(d["stem"], []), 85, self._decomp_match_type(d), decomp=d)

                if not morphology and q_strict:
                    for idxs, d in self._decompose_roman_fallback(q_strict):
                        morphology.append(d)
                        record(idxs, 84, self._decomp_match_type(d), decomp=d)

            if q_strict and len(q_strict) >= 2:
                for sk in _iter_prefix_matches(self._strict_keys, q_strict):
                    bonus = max(0, 6 - (len(sk) - len(q_strict)))
                    record(self.roman_strict[sk], 80 + bonus, "prefix_roman")
            if q_strict_c and len(q_strict_c) >= 2:
                for ck in _iter_prefix_matches(self._compact_keys, q_strict_c):
                    bonus = max(0, 6 - (len(ck) - len(q_strict_c)))
                    record(self.roman_compact[ck], 78 + bonus, "prefix_roman")

            strong_hits = sum(1 for sc, _ in best_scores.values() if sc >= 85)
            if strong_hits < limit and len(q_strict_c) >= 3:
                eff_dist = 1 if len(q_strict_c) <= 4 else max_dist
                for ck in self._compact_keys:
                    if abs(len(ck) - len(q_strict_c)) > eff_dist:
                        continue
                    d = self.g2p._levenshtein(q_strict_c, ck, eff_dist)
                    if 0 < d <= eff_dist:
                        record(self.roman_compact[ck], max(65, 84 - d * 8), f"fuzzy_strict_d{d}")

                for lck in self._loose_compact_keys:
                    if abs(len(lck) - len(q_loose_c)) > eff_dist:
                        continue
                    d = self.g2p._levenshtein(q_loose_c, lck, eff_dist)
                    if 0 < d <= eff_dist:
                        record(self.loose_compact[lck], max(60, 78 - d * 8), f"fuzzy_loose_d{d}")

        ranked = sorted(
            best_scores.items(),
            key=lambda kv: (-kv[1][0], len(self.entries[kv[0]]["word"])),
        )[:limit]

        results: List[Dict[str, Any]] = []
        for idx, (score, mtype) in ranked:
            item: Dict[str, Any] = {
                "score": score,
                "match_type": mtype,
                "entry": self.entries[idx],
            }
            if idx in decomp_by_idx:
                item["decomposition"] = decomp_by_idx[idx]
            results.append(item)

        return {
            "query": raw_q,
            "devanagari_guess": dev_guess,
            "morphology": morphology,
            "results": results,
        }