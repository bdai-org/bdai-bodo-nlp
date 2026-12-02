# BDAI Bodo (`brx`) NLP Toolkit & Translator — बिदै सोदोबबिहुं

An **offline-first, zero-dependency Python toolkit and open linguistic dataset** for the **Bodo language (`brx`)**, developed by the **Bodo Digital Archive Initiative (BDAI)**.

It provides:
1. **Strict G2P & Transliteration** — Devanagari ↔ IPA (`/ɯ/`, `/ɔ/`, aspirated stops, `ज` = `/z/`, coda glide diphthongs) and standardized Bodo Roman (`standard` and `phonetic` profiles).
2. **Morphological Analyzer** — Backtracking prefix + root + suffix decomposition covering **55 prefixes/numeral definitives**, **213 suffixes**, velar-nasal sandhi (`ङ` ↔ `ं`), and dropped-apostrophe (`ʼ`) restoration.
3. **Bodo Numeral & Scale Engine** — Parses cardinal, ordinal (`-थि`), and classifier-prefixed numerals from `0` to trillions (Indian `लाख`/`कौटि` and International `मिलियन`/`बिलियन`/`ट्रिलियन` scales).
4. **Multi-Tier Dictionary Search Index** — Exact Devanagari/Roman, live IME reverse-transliteration, morphological stem lookup, $O(\log N)$ prefix autocomplete, and bounded Levenshtein fuzzy search.
5. **Offline Rule-Based Translator (`brx → en`)** — Grammar- and sense-aware SOV → SVO draft translator grounded in Dr. Madhuram Boro's *Gojou Rawkhanthi* and Dr. Swarna Prabha Chainary's *Boro Rawkhanthi*.
6. **Local Dictionary & Parallel Corpus Workbench** — Web UI (Flask or zero-dependency Python stdlib server) for dictionary search, interactive affix inspection, post-editing translations, and exporting validated `parallel_brx_en.jsonl` / `.tsv` corpora.

---

## Quickstart

### 1. Installation

Core NLP library (zero external dependencies, Python 3.9+):
```bash
git clone [https://github.com/](https://github.com/)<your-username>/bdai-bodo-nlp.git
cd bdai-bodo-nlp
pip install -e .