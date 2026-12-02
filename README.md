# BDAI Bodo (`brx`) NLP Toolkit & Translator — बिदै सोदोबबिहुं

An **offline-first, zero-dependency Python toolkit and open linguistic dataset** for the **Bodo language (`brx`)**, developed by the **Bodo Digital Archive Initiative (BDAI)**.

It provides:
1. **Strict G2P & Transliteration** — Devanagari ↔ IPA (`/ɯ/`, `/ɔ/`, aspirated stops, `ज` = `/z/`, coda glide diphthongs) and standardized Bodo Roman (`standard` and `phonetic` profiles).
2. **Morphological Analyzer** — Backtracking prefix + root + suffix decomposition covering **55 prefixes/numeral definitives**, **213 suffixes**, velar-nasal sandhi (`ङ` ↔ `ं`), and dropped-apostrophe (`ʼ`) restoration.
3. **Bodo Numeral & Scale Engine** — Parses cardinal, ordinal (`-थि`), and classifier-prefixed numerals from `0` to trillions (Indian `लाख`/`कौटि` and International `मिलियन`/`बिलियन`/`ट्रिलियन` scales).
4. **Multi-Tier Dictionary Search Index** — Exact Devanagari/Roman, live IME reverse-transliteration, morphological stem lookup, $O(\log N)$ prefix autocomplete, and bounded Levenshtein fuzzy search.
5. **Offline Rule-Based Translator (`brx → en`)** — Grammar- and sense-aware SOV → SVO draft translator grounded in Dr. Madhuram Boro's *Gojou Rawkhanthi* and Dr. Swarna Prabha Chainary's *Boro Rawkhanthi*.
6. **Local Dictionary & Translation Web Workbench** — Browser UI (runs on Flask when installed, or automatically falls back to Python's built-in HTTP server with zero external packages).

---

## Requirements

- **Python 3.9+** (`python --version`)
- **Core dictionary, G2P, translator, and stdlib web server:** zero third-party packages required
- **Optional Flask web backend:** `flask>=3.0` (`[web]` extra)
- **Optional development & test tools:** `pytest>=8.0`, `ruff>=0.6`, `jsonschema>=4.22` (`[dev]` extra)

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/bdai-org/bdai-bodo-nlp.git
cd bdai-bodo-nlp
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install the package and Python dependencies

Choose one option depending on what you need (keep the quotes around `".[...]"` in PowerShell and zsh):

```powershell
# Option A: Core toolkit + stdlib web server (zero external dependencies)
pip install -e .

# Option B: Recommended — Core toolkit + Flask web server for `bdai serve`
pip install -e ".[web]"

# Option C: Full developer setup (Flask + pytest + ruff)
pip install -e ".[web,dev]"
```

---

## Running the Local Web Workbench (`bdai serve`)

From the project root directory (so `data/` is detected automatically):

```bash
bdai serve --host 127.0.0.1 --port 5000
```

Then open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.

Useful flags:
- `--read-only` — disable saving new parallel corpus edits from the UI
- `--data-dir PATH` — point to a custom `data/` directory
- `--debug` — enable Flask debug mode (when `flask` is installed)

---

## CLI Usage

```bash
# Search the Bodo dictionary (Devanagari or Roman)
bdai search "अखा" --limit 5
bdai search "okha"

# Morphologically decompose a word
bdai decompose "बिजाबफोरखौ"

# Convert Bodo Devanagari to strict IPA and Roman
bdai g2p "मोजां फरायसा जा"

# Translate Bodo text to draft English (brx -> en)
bdai translate "आंनि मुङा अन्जय दैमारि।"
```

---

## Running Tests & Linting

```bash
ruff check src tests
pytest -v
```

---

## Licensing

- **Code (`src/`, `tests/`):** MIT License — see [`LICENSE-CODE`](LICENSE-CODE).
- **Linguistic Data (`data/`):** CC-BY-4.0 — see [`LICENSE-DATA`](LICENSE-DATA).