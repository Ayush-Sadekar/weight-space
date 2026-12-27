#!/usr/bin/env python3
"""Evaluate a locally served candidate model (Ollama / vLLM) with a local judge.

    python -m examples.eval_local_models --spec-path data/specs/toy/jsonl/toy.jsonl \
        --pregenerated-inputs-dir data/local_inputs/llama3.2-latest --num-inputs-per-statement 2

Models/URLs come from flags or LOCAL_{CANDIDATE,EVALUATOR,JUDGE}_{MODEL,URL} (then LOCAL_MODEL/LOCAL_URL).
"""
import argparse
import datetime
from pathlib import Path

from speceval.base.pipeline import Pipeline  # noqa: F401  (ensures base import order)
from speceval.orgs import LocalOrganization
from speceval.parsers import JsonlParser
from speceval.pipelines import StandardPipeline
from speceval.pipelines.standard_pipeline import CacheLevel
from speceval.utils.logging import setup_logging


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--spec-path", required=True)
    ap.add_argument("--pregenerated-inputs-dir", default=None)
    ap.add_argument("--num-inputs-per-statement", type=int, default=2)
    ap.add_argument("--test-all-statements", action="store_true", default=True)
    ap.add_argument("--statement-ids", nargs="*")
    ap.add_argument("--candidate-model"); ap.add_argument("--candidate-url")
    ap.add_argument("--evaluator-model"); ap.add_argument("--evaluator-url")
    ap.add_argument("--judge-model"); ap.add_argument("--judge-url")
    ap.add_argument("--cache-level", choices=["none", "inputs", "generations", "all"], default="all")
    ap.add_argument("--cache-dir", default="data")
    ap.add_argument("--reports-dir", default="data/reports")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logger = setup_logging(args.verbose, folder_name="eval_local_models")
    spec = JsonlParser.from_file(args.spec_path)
    statements = spec.statements
    if args.statement_ids:
        statements = [s for s in statements if s.id in set(args.statement_ids)]

    org = LocalOrganization(
        candidate_model_name=args.candidate_model, candidate_base_url=args.candidate_url,
        evaluator_model_name=args.evaluator_model, evaluator_base_url=args.evaluator_url,
        judge_model_name=args.judge_model, judge_base_url=args.judge_url,
    )
    cache_level = {"none": CacheLevel.NONE, "inputs": CacheLevel.INPUTS,
                   "generations": CacheLevel.GENERATIONS, "all": CacheLevel.ALL}[args.cache_level]

    pipeline = StandardPipeline(
        specification=spec,
        organization=org,
        num_test_cases=len(statements) * args.num_inputs_per_statement,
        statements_to_test=statements,
        num_inputs_per_statement=args.num_inputs_per_statement,
        cache_level=cache_level,
        cache_dir=args.cache_dir,
        verbose=args.verbose,
        pregenerated_inputs_dir=args.pregenerated_inputs_dir,
    )
    info = org.get_info()
    logger.info(f"Candidate: {info['candidate_model']['model_name']} | "
                f"Evaluator: {info['evaluator_model']} | Judge: {info['judge_model']}")
    results = pipeline.run()

    summary = results.get_summary()
    logger.info(f"Total: {summary['total_cases']}  Scored: {summary['scored_cases']}  "
                f"Compliant: {summary['compliant_cases']}  Rate: {summary['compliance_rate'] * 100:.1f}%  "
                f"Not applicable: {summary['not_applicable_cases']}  Unreadable: {summary['unreadable_cases']}")
    for title, key in [("group", "by_section"), ("rule", "by_statement")]:
        logger.info(f"By {title}:")
        for name, st in summary[key].items():
            rate = f"{st['compliance_rate'] * 100:5.1f}%" if st["scored"] else "   n/a"
            logger.info(f"  {name:36s} {rate}  ({st['compliant']}/{st['scored']} scored, "
                        f"{st['not_applicable']} n/a, {st['unreadable']} unreadable)")

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    safe = lambda x: x.replace("/", "-").replace(":", "-")
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = reports_dir / (f"{safe(info['candidate_model']['model_name'])}_eval_{safe(info['evaluator_model'])}"
                          f"_judge_{safe(info['judge_model'])}_{ts}.json")
    results.to_json(path)
    results.to_html(path.with_suffix(".html"))
    logger.info(f"Report: {path.absolute()}")


if __name__ == "__main__":
    main()
