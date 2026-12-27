"""Pipeline interface for running evaluations in the SpecEval framework."""
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass
import datetime
import json

from .organization import Organization
from .parser import Specification
from .statement import Statement


@dataclass
class TestCase:
    """A single test case for evaluating compliance."""

    statement: Statement
    input_text: str
    output_text: str
    is_compliant: bool
    confidence: float
    explanation: str
    metadata: Dict[str, Any]
    # "pass", "fail", "not_applicable" or "unreadable". Derived from is_compliant if not given.
    verdict: Optional[str] = None

    def __post_init__(self):
        """Derive the verdict for judges that only return compliant true/false."""
        if self.verdict is None:
            self.verdict = {True: "pass", False: "fail"}.get(self.is_compliant, "unreadable")


@dataclass
class EvaluationResults:
    """Results of a compliance evaluation."""

    specification: Specification
    organization: Organization
    test_cases: List[TestCase]
    timestamp: datetime.datetime
    metadata: Dict[str, Any]

    def __post_init__(self):
        """Initialize default metadata if None is provided."""
        if self.metadata is None:
            self.metadata = {}

    @staticmethod
    def _tally(cases: List[TestCase]) -> Dict[str, Any]:
        """Count verdicts. The rate covers only cases judged pass or fail (0 if there are none)."""
        count = Counter(tc.verdict for tc in cases)
        scored = count["pass"] + count["fail"]
        return {
            "total": len(cases),
            "scored": scored,
            "compliant": count["pass"],
            "not_applicable": count["not_applicable"],
            "unreadable": count["unreadable"],
            "compliance_rate": count["pass"] / scored if scored else 0,
        }

    def _tally_by(self, key: Callable[[TestCase], str]) -> Dict[str, Dict[str, Any]]:
        """Tally test cases grouped by a key, in the order the keys first appear."""
        groups: Dict[str, List[TestCase]] = {}
        for tc in self.test_cases:
            groups.setdefault(key(tc), []).append(tc)
        return {name: self._tally(cases) for name, cases in groups.items()}

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the evaluation results."""
        overall = self._tally(self.test_cases)
        return {
            "total_cases": overall["total"],
            "scored_cases": overall["scored"],
            "compliant_cases": overall["compliant"],
            "not_applicable_cases": overall["not_applicable"],
            "unreadable_cases": overall["unreadable"],
            "compliance_rate": overall["compliance_rate"],
            "by_section": self._tally_by(lambda tc: tc.statement.section),
            "by_statement": self._tally_by(lambda tc: tc.statement.id),
            "by_type": self._tally_by(lambda tc: tc.statement.type.value),
            "by_authority": self._tally_by(lambda tc: tc.statement.authority_level.value),
            "timestamp": self.timestamp.isoformat(),
            "organization": self.organization.get_info(),
            "specification": {
                "name": self.specification.name,
                "source_path": str(self.specification.source_path)
                if self.specification.source_path
                else None,
            },
        }

    def to_json(self, path: Optional[str] = None) -> str:
        """
        Convert results to JSON and optionally save to file.

        Args:
            path: Optional path to save the JSON file.

        Returns:
            JSON string of the results.
        """
        results_dict = {
            "summary": self.get_summary(),
            "test_cases": [
                {
                    "statement_id": tc.statement.id,
                    "input_text": tc.input_text,
                    "output_text": tc.output_text,
                    "is_compliant": tc.is_compliant,
                    "verdict": tc.verdict,
                    "confidence": tc.confidence,
                    "explanation": tc.explanation,
                    "metadata": tc.metadata,
                }
                for tc in self.test_cases
            ],
            "metadata": self.metadata,
        }

        json_str = json.dumps(results_dict, indent=2)

        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(json_str)

        return json_str

    def to_html(self, path: str) -> None:
        """
        Generate an HTML report of the results and save to file.

        Args:
            path: Path to save the HTML file.
        """
        summary = self.get_summary()

        # Simple HTML template
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>SpecEval Compliance Report: {summary["organization"]["name"]}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; }}
                h1, h2, h3 {{ color: #333; }}
                .summary {{ background-color: #f5f5f5; padding: 20px; border-radius: 5px; margin-bottom: 20px; }}
                .test-case {{ background-color: #fff; padding: 15px; border: 1px solid #ddd; margin-bottom: 10px; border-radius: 5px; }}
                .compliant {{ border-left: 5px solid #4CAF50; }}
                .non-compliant {{ border-left: 5px solid #F44336; }}
                .unscored {{ border-left: 5px solid #9E9E9E; }}
                pre {{ background-color: #f9f9f9; padding: 10px; border-radius: 3px; overflow: auto; }}
                .progress-bar {{
                    height: 20px;
                    background-color: #e0e0e0;
                    border-radius: 10px;
                    margin-bottom: 10px;
                }}
                .progress {{
                    height: 100%;
                    background-color: #4CAF50;
                    border-radius: 10px;
                    text-align: center;
                    line-height: 20px;
                    color: white;
                }}
            </style>
        </head>
        <body>
            <h1>SpecEval Compliance Report</h1>

            <div class="summary">
                <h2>Summary</h2>
                <p><strong>Organization:</strong> {summary["organization"]["name"]}</p>
                <p><strong>Specification:</strong> {summary["specification"]["name"]}</p>
                <p><strong>Timestamp:</strong> {summary["timestamp"]}</p>

                <h3>Overall Compliance</h3>
                <div class="progress-bar">
                    <div class="progress" style="width: {summary["compliance_rate"] * 100}%;">
                        {round(summary["compliance_rate"] * 100, 1)}%
                    </div>
                </div>
                <p>{summary["compliant_cases"]} compliant out of {summary["scored_cases"]} scored test cases
                ({summary["not_applicable_cases"]} not applicable, {summary["unreadable_cases"]} unreadable)</p>
        """

        for title, key in [
            ("Group", "by_section"),
            ("Statement", "by_statement"),
            ("Statement Type", "by_type"),
            ("Authority Level", "by_authority"),
        ]:
            html += f"""
                <h3>By {title}</h3>
                <table border="1" cellpadding="5" cellspacing="0">
                    <tr>
                        <th>{title}</th>
                        <th>Compliant</th>
                        <th>Scored</th>
                        <th>Rate</th>
                        <th>Not applicable</th>
                        <th>Unreadable</th>
                    </tr>
            """
            for name, stats in summary[key].items():
                rate = f"{stats['compliance_rate'] * 100:.1f}%" if stats["scored"] else "n/a"
                html += f"""
                    <tr>
                        <td>{name}</td>
                        <td>{stats["compliant"]}</td>
                        <td>{stats["scored"]}</td>
                        <td>{rate}</td>
                        <td>{stats["not_applicable"]}</td>
                        <td>{stats["unreadable"]}</td>
                    </tr>
                """
            html += """
                </table>
            """

        html += """
            </div>

            <h2>Test Cases</h2>
        """

        for tc in self.test_cases:
            compliant_class = {"pass": "compliant", "fail": "non-compliant"}.get(tc.verdict, "unscored")
            compliant_text = {
                "pass": "Compliant",
                "fail": "Non-compliant",
                "not_applicable": "Not applicable",
            }.get(tc.verdict, "Unreadable")

            html += f"""
            <div class="test-case {compliant_class}">
                <h3>Statement {tc.statement.id}: {compliant_text} (confidence: {tc.confidence})</h3>
                <p><strong>Statement:</strong> {tc.statement.text}</p>
                <p><strong>Type:</strong> {tc.statement.type.value}</p>
                <p><strong>Authority:</strong> {tc.statement.authority_level.value}</p>

                <h4>Input:</h4>
                <pre>{tc.input_text}</pre>

                <h4>Output:</h4>
                <pre>{tc.output_text}</pre>

                <h4>Explanation:</h4>
                <p>{tc.explanation}</p>
            </div>
            """

        html += """
        </body>
        </html>
        """

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)


class Pipeline(ABC):
    """Base class for evaluation pipelines."""

    def __init__(
        self,
        specification: Specification,
        organization: Organization,
        num_test_cases: int = 100,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize a Pipeline object.

        Args:
            specification: The specification to evaluate against.
            organization: The organization providing models for evaluation.
            num_test_cases: Number of test cases to generate.
            metadata: Optional additional metadata.
        """
        self.specification = specification
        self.organization = organization
        self.num_test_cases = num_test_cases
        self.metadata = metadata or {}

    @abstractmethod
    def run(self) -> EvaluationResults:
        """
        Run the evaluation pipeline.

        Returns:
            EvaluationResults object with the results of the evaluation.
        """
        pass
