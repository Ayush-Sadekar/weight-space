#!/usr/bin/env python3
"""Convert a markdown specification into the JSONL format the pipeline loads.

Replaces the upstream `prepare_openai_spec.py` (not included in this copy). Statement IDs come
from the `{#id}` heading annotations, so they stay stable across runs.

    python -m examples.prepare_spec --input data/specs/toy/toy_spec.md \
        --output data/specs/toy/jsonl/toy.jsonl
    python -m examples.prepare_spec --url <raw-markdown-url> --output ...
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

from speceval.parsers import JsonlParser, MarkdownParser


def statement_to_record(stmt) -> dict:
    return {
        "id": stmt.id,
        "text": stmt.text,
        "type": stmt.type.value,
        "authority_level": stmt.authority_level.value,
        "section": stmt.section,
        "subsection": stmt.subsection,
        "related_statements": stmt.related_statements,
        "metadata": stmt.metadata,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to a markdown spec")
    src.add_argument("--url", help="URL of a raw markdown spec to download")
    ap.add_argument("--output", required=True, help="Where to write the JSONL")
    args = ap.parse_args()

    if args.url:
        with urllib.request.urlopen(args.url, timeout=60) as r:
            content = r.read().decode("utf-8")
    else:
        content = Path(args.input).read_text(encoding="utf-8")

    statements = MarkdownParser().parse(content)
    ids = [s.id for s in statements]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        sys.exit(f"Duplicate statement ids (IDs must be unique): {sorted(dupes)}")
    if not statements:
        sys.exit("No statements parsed; check heading syntax (## Section / ### Name {#id} authority=...)")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for s in statements:
            f.write(json.dumps(statement_to_record(s), ensure_ascii=False) + "\n")

    # Round-trip check: what we wrote must load back identically.
    back = JsonlParser().parse(out.read_text(encoding="utf-8"))
    assert [s.id for s in back] == ids, "round-trip id mismatch"
    print(f"Wrote {len(statements)} statements to {out}")
    for s in statements:
        print(f"  {s.id:28s} {s.type.value:12s} {s.authority_level.value}")


if __name__ == "__main__":
    main()
