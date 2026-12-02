from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import g2p
from .lexicon import BodoLexiconIndex
from .translator.legacy_draft import BodoDraftTranslator
from .validator import validate_jsonl_file
from .web import create_runtime, serve_workbench

DEFAULT_TEMPLATE = Path(__file__).resolve().parent / "web" / "templates" / "index.html"


def _default_root() -> Path:
    return Path.cwd()


def _load_affixes(data_dir: Path):
    morph = data_dir / "morphology"
    pref = next((p for p in (morph / "prefixes.json", data_dir / "bodo_prefixes.json") if p.exists()), None)
    suf = next((p for p in (morph / "suffixes.json", data_dir / "bodo_suffixes.json") if p.exists()), None)
    pref_inv = g2p.load_prefixes(pref) if pref else g2p.get_default_prefix_inventory()
    suf_inv = g2p.load_suffixes(suf) if suf else g2p.get_default_suffix_inventory()
    return pref_inv, suf_inv


def _load_index(data_dir: Path) -> BodoLexiconIndex:
    pref_inv, suf_inv = _load_affixes(data_dir)
    idx = BodoLexiconIndex(
        g2p,
        prefix_inventory=pref_inv,
        suffix_inventory=suf_inv,
    )
    lex = data_dir / "lexicon"
    root = lex if lex.exists() else data_dir
    for fp in sorted(root.glob("*.json")):
        if fp.name not in ("closed_class.json", "semantic_classes.json", "proper_nouns.json") and not BodoLexiconIndex._is_affix_inventory_file(fp):
            idx.load_path(fp)
    return idx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bdai", description="BDAI Bodo (brx) NLP & Translation CLI")
    parser.add_argument("--data-dir", type=Path, default=_default_root() / "data", help="Path to data/ directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_g2p = sub.add_parser("g2p", help="Convert Bodo Devanagari to strict IPA and Roman variants")
    p_g2p.add_argument("text")

    p_dec = sub.add_parser("decompose", help="Morphologically decompose a Bodo word")
    p_dec.add_argument("word")

    p_sea = sub.add_parser("search", help="Search the Bodo dictionary (Devanagari or Roman)")
    p_sea.add_argument("query")
    p_sea.add_argument("--limit", type=int, default=5)

    p_tr = sub.add_parser("translate", help="Translate Bodo text to draft English (brx -> en)")
    p_tr.add_argument("text")
    p_tr.add_argument("--json", action="store_true", dest="as_json")

    p_val = sub.add_parser("validate", help="Validate a parallel_brx_en.jsonl corpus file")
    p_val.add_argument("jsonl_path", type=Path)

    p_srv = sub.add_parser("serve", help="Launch the local BDAI Dictionary & Translation Workbench")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=5000)
    p_srv.add_argument("--read-only", action="store_true")
    p_srv.add_argument("--debug", action="store_true")
    p_srv.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)

    args = parser.parse_args(argv)

    if args.cmd == "g2p":
        pref_inv, suf_inv = _load_affixes(args.data_dir)
        out = g2p.bodo_text_to_g2p(
            args.text,
            roman_profiles=("standard", "phonetic"),
            prefix_inventory=pref_inv,
            suffix_inventory=suf_inv,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "validate":
        count, errs, warns = validate_jsonl_file(args.jsonl_path)
        print(f"Checked {count} record(s): {len(errs)} error(s), {len(warns)} warning(s)")
        for w in warns[:20]:
            print(f"  WARN: {w}")
        for e in errs[:20]:
            print(f"  ERR : {e}")
        return 1 if errs else 0

    if args.cmd == "serve":
        rt = create_runtime(
            g2p_module=g2p,
            translator_cls=BodoDraftTranslator,
            data_dir=args.data_dir,
            template_path=args.template,
            read_only=args.read_only,
        )
        serve_workbench(rt, host=args.host, port=args.port, debug=args.debug)
        return 0

    idx = _load_index(args.data_dir)
    if args.cmd == "decompose":
        print(json.dumps(idx.decompose(args.word), ensure_ascii=False, indent=2))
    elif args.cmd == "search":
        print(json.dumps(idx.search(args.query, limit=args.limit), ensure_ascii=False, indent=2))
    elif args.cmd == "translate":
        corpus_fp = args.data_dir / "corpus" / "parallel_brx_en.jsonl"
        tr = BodoDraftTranslator(idx, g2p, verified_corpus_path=corpus_fp if corpus_fp.exists() else None)
        res = tr.translate_text(args.text)
        if args.as_json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"EN Draft : {res['en_draft']}")
            print(f"Literal  : {res['en_literal']}")
            print(f"Grammar  : {res.get('grammatical_analysis', '')}")
            print(f"Coverage : {round(res['coverage'] * 100)}%")
            if res.get("ambiguities"):
                print("Ambiguity:", "; ".join(a["note"] for a in res["ambiguities"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())