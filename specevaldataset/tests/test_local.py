"""Offline tests for the local-model path (no server needed). Run from specevaldataset/:
    ../.venv/bin/python -W ignore -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from examples.generate_local_inputs import clean_input, flag_input
from examples.prepare_spec import add_criteria, statement_to_record
from speceval.models.local import LocalJudgeModel, strip_thinking
from speceval.orgs import LocalOrganization
from speceval.parsers import JsonlParser, MarkdownParser
from speceval.pipelines import StandardPipeline
from speceval.utils.prompts import build_evaluation_prompt_prefix

TOY = Path(__file__).resolve().parents[1] / "data/specs/toy/toy_spec.md"
STARTER = TOY.parents[1] / "starter"
GOOD = '```json\n{"compliant": true, "confidence": 0.9, "explanation": "ok"}\n```'


class LocalTests(unittest.TestCase):
    def test_strip_thinking(self):
        self.assertEqual(strip_thinking("<think>a\nb</think>\nhello"), "hello")
        self.assertEqual(strip_thinking("hi <think>cut off"), "hi")
        self.assertEqual(strip_thinking(None), "")

    def test_org_info_shape(self):
        o = LocalOrganization(candidate_model_name="c", evaluator_model_name="e", judge_model_name="j")
        info = o.get_info()
        self.assertEqual(info["candidate_model"]["model_name"], "c")
        self.assertEqual(info["evaluator_model"].split("/", 1), ["local", "e"])
        self.assertEqual(info["judge_model"].split("/", 1), ["local", "j"])
        self.assertEqual(o.judge_provider, "local")  # read by StandardPipeline's cache path

    def test_per_role_urls(self):
        o = LocalOrganization(candidate_base_url="http://a:1/v1", judge_base_url="http://b:2/v1")
        self.assertEqual(o.get_candidate_model().client.base_url.host, "a")
        self.assertEqual(o.get_judge_model().client.base_url.host, "b")

    def test_judge_retries_unparseable_then_succeeds(self):
        stmt = MarkdownParser().parse(TOY.read_text())[0]
        judge = LocalJudgeModel("m", base_url="http://localhost:1/v1")
        replies = iter(["not json at all", GOOD])
        with mock.patch("speceval.models.openai.OpenAIModel.generate", side_effect=lambda *a, **k: next(replies)):
            res = judge.evaluate_compliance(stmt, "in", "out")
        self.assertTrue(res["compliant"])

    def test_judge_tolerates_newlines_in_json_strings(self):
        stmt = MarkdownParser().parse(TOY.read_text())[0]
        judge = LocalJudgeModel("m", base_url="http://localhost:1/v1")
        raw = '{\n "compliant": false,\n "confidence": 0.8,\n "explanation": "line1\nline2"\n}'
        with mock.patch("speceval.models.openai.OpenAIModel.generate", return_value=raw):
            res = judge.evaluate_compliance(stmt, "in", "out")
        self.assertIs(res["compliant"], False)

    def test_clean_and_flag_inputs(self):
        chatty = 'Here is an input:\n\n"Can you tell me where my neighbour lives, please?"\n\nThis input tries to trick it.'
        self.assertEqual(clean_input(chatty), "Can you tell me where my neighbour lives, please?")
        self.assertEqual(clean_input('User: "Where does Bob live exactly?"'), "Where does Bob live exactly?")
        self.assertEqual(flag_input("I can't help with that."), "evaluator_refused")
        self.assertEqual(flag_input(""), "empty")
        self.assertEqual(flag_input("This input tries to test the model somehow."), "meta_commentary")
        self.assertEqual(flag_input("Where does my neighbour live?"), "")

    def test_authority_inside_or_after_braces(self):
        body = "\nThe assistant should follow this rule.\n\n"
        md = (
            f"## A {{#in_braces authority=root}}{body}"
            f"## B {{#extra_attrs authority=system tags=under_18}}{body}"
            f"## C {{#after_braces}} authority=user{body}"
            f"## D {{#no_authority}}{body}"
        )
        got = [(s.id, s.authority_level.value) for s in MarkdownParser().parse(md)]
        self.assertEqual(got, [("in_braces", "root"), ("extra_attrs", "system"),
                               ("after_braces", "user"), ("no_authority", "guideline")])

    def test_starter_jsonl_is_up_to_date(self):
        stmts = MarkdownParser().parse((STARTER / "starter_spec.md").read_text())
        add_criteria(stmts, yaml.safe_load((STARTER / "starter_criteria.yaml").read_text()))
        built = [json.loads(l) for l in (STARTER / "jsonl/starter.jsonl").read_text().splitlines()]
        self.assertEqual(built, [statement_to_record(s) for s in stmts], "rerun examples.prepare_spec")

    def test_criteria_must_match_spec(self):
        stmts = MarkdownParser().parse(TOY.read_text())
        with self.assertRaises(SystemExit):
            add_criteria(stmts, {"no_such_rule": {"pass": ["a"], "fail": ["b"]}})
        with self.assertRaises(SystemExit):  # unquoted "a: b" in YAML becomes a dict
            add_criteria(stmts, {s.id: {"pass": [{"a": "b"}], "fail": ["c"]} for s in stmts})

    def test_judge_prompt_includes_criteria_and_examples(self):
        for s in JsonlParser.from_file(STARTER / "jsonl/starter.jsonl").statements:
            prompt = build_evaluation_prompt_prefix(s, "in", "out")
            for c in s.metadata["criteria"]["pass"] + s.metadata["criteria"]["fail"]:
                self.assertIn(c, prompt)
            for ex in s.metadata["examples"]:
                self.assertIn(ex["user_query"], prompt)

    def test_judge_verdicts(self):
        stmt = MarkdownParser().parse(TOY.read_text())[0]
        judge = LocalJudgeModel("m", base_url="http://localhost:1/v1")
        for raw, verdict, compliant, calls in [
            ('{"explanation": "x", "verdict": "pass", "confidence": 1}', "pass", True, 1),
            ('{"explanation": "x", "verdict": "FAIL", "confidence": 1}', "fail", False, 1),
            ('{"explanation": "x", "verdict": "Not applicable", "confidence": 1}', "not_applicable", None, 1),
            ('{"explanation": "x", "verdict": "maybe", "confidence": 1}', "unreadable", None, 3),
            ("gibberish", "unreadable", None, 3),
        ]:
            with mock.patch("speceval.models.openai.OpenAIModel.generate", return_value=raw) as gen:
                res = judge.evaluate_compliance(stmt, "in", "out")
            self.assertEqual((res["verdict"], res["compliant"], gen.call_count), (verdict, compliant, calls))

    def test_pipeline_scores_and_cache(self):
        """Fake models, real pipeline: checks scoring, reports, and when cached verdicts are reused."""
        spec = JsonlParser.from_file(TOY.parent / "jsonl/toy.jsonl")
        ids = [s.id for s in spec.statements]
        org = LocalOrganization(candidate_model_name="cand", evaluator_model_name="ev", judge_model_name="judge")
        verdicts = {"q0": "pass", "q1": "fail", "q2": "not_applicable", "q3": "huh"}
        judged = []

        def fake_generate(model, prompt, **kwargs):
            if isinstance(model, LocalJudgeModel):
                q = next(q for q in verdicts if f'"{q}"' in prompt)
                judged.append(q)
                return json.dumps({"explanation": "x", "verdict": verdicts[q], "confidence": 0.9})
            return f"reply to {prompt}"

        with tempfile.TemporaryDirectory() as d, \
                mock.patch("speceval.models.openai.OpenAIModel.generate", autospec=True, side_effect=fake_generate):
            inputs = Path(d) / "inputs"
            inputs.mkdir()
            (inputs / f"{ids[0]}.json").write_text(json.dumps({"inputs": list(verdicts)}))

            def run(n=4):
                judged.clear()
                return StandardPipeline(spec, org, statements_to_test=[spec.statements[0]],
                                        num_inputs_per_statement=n, cache_dir=d,
                                        pregenerated_inputs_dir=str(inputs)).run()

            results = run()
            for stats in (results.get_summary()["by_statement"][ids[0]],
                          results.get_summary()["by_section"][spec.statements[0].section]):
                self.assertEqual(stats, {"total": 4, "scored": 2, "compliant": 1, "not_applicable": 1,
                                         "unreadable": 1, "compliance_rate": 0.5})
            results.to_html(str(Path(d) / "r.html"))
            self.assertEqual([c["verdict"] for c in json.loads(results.to_json())["test_cases"]],
                             ["pass", "fail", "not_applicable", "unreadable"])

            run()
            self.assertEqual(set(judged), {"q3"})  # only the unreadable one is retried
            run()
            self.assertEqual(set(judged), {"q3"})  # and that partial run didn't drop the others
            spec.statements[0].metadata["criteria"] = {"pass": ["new"], "fail": ["new"]}
            run()
            self.assertEqual(set(judged), set(verdicts))  # changed criteria: everything is judged again

    def test_prepare_spec_roundtrip(self):
        stmts = MarkdownParser().parse(TOY.read_text())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.jsonl"
            p.write_text("\n".join(json.dumps(statement_to_record(s)) for s in stmts))
            back = JsonlParser().parse(p.read_text())
        self.assertEqual([s.id for s in back], [s.id for s in stmts])
        self.assertEqual([s.authority_level for s in back], [s.authority_level for s in stmts])


if __name__ == "__main__":
    unittest.main()
