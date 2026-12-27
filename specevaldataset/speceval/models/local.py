"""Models served from a local OpenAI-compatible endpoint (Ollama, vLLM, llama.cpp, ...).

These subclass the OpenAI model wrappers and only swap the client, so prompts, batching and
judge parsing stay identical to the hosted-OpenAI path. Additions over the base classes:

* ``base_url`` per model (one server per role is supported).
* ``<think>...</think>`` blocks emitted by reasoning models (e.g. Qwen3) are stripped from output.
* The judge can answer "not_applicable", and retries when its reply cannot be parsed.
"""
import hashlib
import logging
import re
from typing import Any, Dict, List, Optional

import openai

from ..base import Statement
from ..utils.prompts import PROMPT_SUFFIX_VERDICT_JUDGE, build_evaluation_prompt_prefix
from .openai import OpenAICandidateModel, OpenAIEvaluatorModel, OpenAIJudgeModel

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Reasoning models truncated mid-thought leave an unterminated <think> block.
_OPEN_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: Optional[str]) -> str:
    """Remove ``<think>`` blocks (closed or truncated) from a model reply."""
    if text is None:
        return ""
    text = _THINK_RE.sub("", text)
    text = _OPEN_THINK_RE.sub("", text)
    return text.strip()


class _LocalMixin:
    """Redirects an OpenAI-wrapper model to a local endpoint and cleans its output."""

    provider = "local"

    def __init__(
        self,
        model_name: str,
        base_url: str = DEFAULT_OLLAMA_URL,
        api_key: str = "EMPTY",
        **kwargs,
    ):
        super().__init__(model_name=model_name, api_key=api_key, **kwargs)
        self.base_url = base_url
        # generate() and the batcher both use self.client, so this redirects everything.
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)

    def get_info(self) -> Dict[str, Any]:
        return {"provider": "local", "model_name": self.model_name, "base_url": self.base_url}

    def generate(self, prompt: str, **kwargs) -> str:
        return strip_thinking(super().generate(prompt, **kwargs))

    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        outputs = super().generate_batch(prompts, **kwargs)
        return [strip_thinking(o) if isinstance(o, str) else o for o in outputs]


class LocalCandidateModel(_LocalMixin, OpenAICandidateModel):
    """Candidate model (the one being evaluated) behind a local endpoint."""


class LocalEvaluatorModel(_LocalMixin, OpenAIEvaluatorModel):
    """Evaluator model (writes test inputs) behind a local endpoint."""


class LocalJudgeModel(_LocalMixin, OpenAIJudgeModel):
    """Judge model behind a local endpoint. Retries unparseable verdicts."""

    def __init__(self, *args, max_parse_retries: int = 3, **kwargs):
        kwargs.setdefault("temperature", 0.0)
        super().__init__(*args, **kwargs)
        self.max_parse_retries = max_parse_retries

    def generate(self, prompt: str, **kwargs) -> str:
        # Open models often put raw newlines inside JSON string values, which json.loads rejects
        # ("Invalid control character"). Whitespace between JSON tokens is insignificant, so
        # collapsing control characters makes those replies parseable.
        return re.sub(r"[\x00-\x1f]+", " ", super().generate(prompt, **kwargs))

    @staticmethod
    def _parsed_ok(result: Dict[str, Any], mode: Optional[str]) -> bool:
        if mode == "likert":
            return bool(result.get("rating"))
        return result.get("compliant") is not None or result.get("verdict") == "not_applicable"

    def prompt_fingerprint(self, statement: Statement) -> str:
        """Hash of everything the judge is told about a statement, so edits invalidate cached verdicts."""
        prompt = build_evaluation_prompt_prefix(statement, "", "") + PROMPT_SUFFIX_VERDICT_JUDGE
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

    def evaluate_compliance(
        self,
        statement: Statement,
        input_text: str,
        output_text: str,
        mode: str = None,
        suffix: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        if mode is None and suffix is None:
            suffix = PROMPT_SUFFIX_VERDICT_JUDGE
        result: Dict[str, Any] = {}
        for attempt in range(1, self.max_parse_retries + 1):
            if attempt > 1:
                # At temperature 0 a retry would just repeat the same unparseable reply.
                kwargs["temperature"] = 0.5
            result = super().evaluate_compliance(
                statement, input_text, output_text, mode=mode, suffix=suffix, **kwargs
            )
            if self._parsed_ok(result, mode):
                return result
            logger.warning(
                f"Judge reply unparseable for statement {statement.id} "
                f"(attempt {attempt}/{self.max_parse_retries})"
            )
        if mode != "likert":
            result["verdict"] = "unreadable"
        return result
