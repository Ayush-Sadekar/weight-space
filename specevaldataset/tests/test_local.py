"""Offline tests for the local-model path (no server needed). Run from specevaldataset/:
    ../.venv/bin/python -W ignore -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from examples.generate_local_inputs import clean_input, flag_input
from examples.prepare_spec import statement_to_record
from speceval.models.local import LocalJudgeModel, strip_thinking
from speceval.orgs import LocalOrganization
from speceval.parsers import JsonlParser, MarkdownParser

TOY = Path(__file__).resolve().parents[1] / "data/specs/toy/toy_spec.md"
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
