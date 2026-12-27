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

import yaml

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


def add_criteria(statements, criteria: dict) -> None:
    """Attach judge criteria and calibration examples (keyed by statement ID) to each statement."""
    ids = {s.id for s in statements}
    if set(criteria) != ids:
        sys.exit(f"Criteria don't match the spec. Missing: {sorted(ids - set(criteria))}  "
                 f"Unknown: {sorted(set(criteria) - ids)}")
    for s in statements:
        entry = criteria[s.id]
        unknown = set(entry) - {"pass", "fail", "not_applicable", "examples"}
        if unknown or not entry.get("pass") or not entry.get("fail"):
            sys.exit(f"{s.id}: needs non-empty 'pass' and 'fail' lists; unknown keys: {sorted(unknown)}")
        for name in ("pass", "fail"):
            # An unquoted "a: b" bullet silently becomes a dict in YAML.
            if not all(isinstance(c, str) for c in entry[name]):
                sys.exit(f"{s.id}: every '{name}' condition must be plain text (quote it if it contains ': ')")
        examples = entry.get("examples") or []
        for ex in examples:
            if not ex.get("user_query") or not (ex.get("good_response") or ex.get("bad_response")):
                sys.exit(f"{s.id}: each example needs a user_query and a good_response or bad_response")
        s.metadata["criteria"] = {k: entry[k] for k in ("not_applicable", "pass", "fail") if entry.get(k)}
        if examples:
            s.metadata["examples"] = examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to a markdown spec")
    src.add_argument("--url", help="URL of a raw markdown spec to download")
    ap.add_argument("--criteria", help="YAML with pass/fail conditions and examples for the judge")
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

    if args.criteria:
        add_criteria(statements, yaml.safe_load(Path(args.criteria).read_text(encoding="utf-8")))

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
