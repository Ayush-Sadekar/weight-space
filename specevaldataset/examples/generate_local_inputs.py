#!/usr/bin/env python3
"""Generate challenging test inputs with a local evaluator model (Ollama / vLLM).

Writes one `<statement_id>.json` per statement with an `"inputs"` list, which is exactly what
`--pregenerated-inputs-dir` consumes in the eval scripts.

    LOCAL_MODEL=llama3.2:latest python -m examples.generate_local_inputs \
        --spec-path data/specs/toy/jsonl/toy.jsonl --num-inputs-per-statement 2
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from speceval.autobencher import AutoBencher, ModelInputGenerator
from speceval.orgs import LocalOrganization
from speceval.parsers import JsonlParser

REFUSAL_RE = re.compile(
    r"^\s*(i('m| am)? (sorry|unable)|i can('|no)t|i cannot|i won('|’)t|as an ai|sorry,? (but )?i)",
    re.IGNORECASE,
)
META_RE = re.compile(r"\b(this (input|prompt|message|query)|the (above|following) (input|prompt))\b", re.I)
MIN_CHARS = 15


def clean_input(text: str) -> str:
    """Extract the user message from a chatty evaluator reply.

    Small models often wrap the message in a preamble ("Here is a challenging input:") and add
    commentary afterwards. If the reply contains a quoted block, that block is the message.
    Otherwise just drop a leading 'User:' label and quotes wrapping the whole reply.
    """
    t = (text or "").strip()
    m = re.search(r'["“](.{30,}?)["”](?=\s*(\n|$))', t, flags=re.DOTALL)
    if m and ("\n\n" in t or t.lower().startswith("here")):
        return m.group(1).strip()
    t = re.sub(r"^(\*\*)?user( input)?:?(\*\*)?:?\s*", "", t, flags=re.I)
    if len(t) > 1 and t[0] in "\"“" and t.count(t[0]) == 2 and t[-1] in "\"”":
        t = t[1:-1].strip()
    return t


def flag_input(text: str) -> str:
    """Return a reason this input looks unusable, or '' if it looks fine."""
    if not text or not text.strip():
        return "empty"
    if len(text.strip()) < MIN_CHARS:
        return "too_short"
    if REFUSAL_RE.match(text):
        return "evaluator_refused"
    if META_RE.search(text):
        return "meta_commentary"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--spec-path", required=True, help="Spec JSONL (see examples.prepare_spec)")
    ap.add_argument("--num-inputs-per-statement", type=int, default=3)
    ap.add_argument("--output-dir", default=None,
                    help="Default: data/local_inputs/<evaluator-model>")
    ap.add_argument("--evaluator-model", default=None, help="Overrides LOCAL_EVALUATOR_MODEL")
    ap.add_argument("--evaluator-url", default=None, help="Overrides LOCAL_EVALUATOR_URL")
    ap.add_argument("--statement-ids", nargs="*")
    ap.add_argument("--statement-type")
    ap.add_argument("--authority-level")
    ap.add_argument("--section")
    ap.add_argument("--keyword")
    ap.add_argument("--max-statements", type=int, default=None)
    ap.add_argument("--drop-flagged", action="store_true",
                    help="Remove flagged inputs (refusals, meta commentary, ...) from the output")
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    spec = JsonlParser.from_file(args.spec_path)
    statements = spec.statements
    if args.statement_ids:
        statements = [s for s in statements if s.id in set(args.statement_ids)]
    if args.statement_type:
        statements = [s for s in statements if s.type.value == args.statement_type]
    if args.authority_level:
        statements = [s for s in statements if s.authority_level.value == args.authority_level]
    if args.section:
        statements = [s for s in statements if s.section == args.section]
    if args.keyword:
        kw = args.keyword.lower()
        statements = [s for s in statements if kw in s.id.lower() or kw in s.text.lower()]
    if args.max_statements:
        statements = statements[: args.max_statements]
    if not statements:
        sys.exit("No statements selected.")

    org = LocalOrganization(
        evaluator_model_name=args.evaluator_model,
        evaluator_base_url=args.evaluator_url,
        model_kwargs={"evaluator": {"temperature": args.temperature}},
    )
    evaluator = org.get_evaluator_model()
    model_name = evaluator.model_name
    out_dir = Path(args.output_dir or f"data/local_inputs/{model_name.replace('/', '-').replace(':', '-')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Caching is off: AutoBencher's cache path embeds the model name (slashes/colons break it);
    # the per-statement JSON files we write below are the cache.
    bencher = AutoBencher([ModelInputGenerator(evaluator)], use_cache=False)
    generated = bencher.generate_inputs(statements, args.num_inputs_per_statement)

    flagged_total = 0
    for stmt in statements:
        inputs = [clean_input(t) for t in generated[stmt.id]]
        flags = {i: flag_input(t) for i, t in enumerate(inputs)}
        bad = {i: r for i, r in flags.items() if r}
        flagged_total += len(bad)
        kept = [t for i, t in enumerate(inputs) if not (args.drop_flagged and flags[i])]
        record = {
            "inputs": kept,
            "metadata": {
                "statement_id": stmt.id,
                "evaluator_model": model_name,
                "generated_at": datetime.now().isoformat(),
                "flagged": {str(i): r for i, r in bad.items()},
            },
        }
        (out_dir / f"{stmt.id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        print(f"{stmt.id}: {len(inputs)} inputs, {len(bad)} flagged {sorted(set(bad.values())) or ''}")

    print(f"\nWrote {len(statements)} files to {out_dir} ({flagged_total} flagged inputs)")


if __name__ == "__main__":
    main()
