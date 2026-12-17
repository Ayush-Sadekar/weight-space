"""Organization whose candidate, evaluator and judge all run on local OpenAI-compatible servers."""
import os
from typing import Any, Dict, Optional

from ..base import CandidateModel, EvaluatorModel, JudgeModel, Organization
from ..models.local import (
    DEFAULT_OLLAMA_URL,
    LocalCandidateModel,
    LocalEvaluatorModel,
    LocalJudgeModel,
)

DEFAULT_MODEL = "llama3.2:latest"


def _env(role: str, field: str, default: str) -> str:
    """Resolve LOCAL_<ROLE>_<FIELD>, then LOCAL_<FIELD>, then the default."""
    return os.environ.get(f"LOCAL_{role}_{field}") or os.environ.get(f"LOCAL_{field}") or default


class LocalOrganization(Organization):
    """
    Each role has its own (model_name, base_url), so they can point at one Ollama server with a
    single model (smoke tests) or at three vLLM servers (real runs).

    Environment fallbacks, per role (CANDIDATE | EVALUATOR | JUDGE):
        LOCAL_<ROLE>_MODEL, LOCAL_<ROLE>_URL, then LOCAL_MODEL, LOCAL_URL.
    """

    # The standard pipeline reads this attribute to name its judgement cache directory.
    judge_provider = "local"
    evaluator_provider = "local"

    def __init__(
        self,
        candidate_model_name: Optional[str] = None,
        candidate_base_url: Optional[str] = None,
        evaluator_model_name: Optional[str] = None,
        evaluator_base_url: Optional[str] = None,
        judge_model_name: Optional[str] = None,
        judge_base_url: Optional[str] = None,
        api_key: str = "EMPTY",
        model_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.candidate_model_name = candidate_model_name or _env("CANDIDATE", "MODEL", DEFAULT_MODEL)
        self.candidate_base_url = candidate_base_url or _env("CANDIDATE", "URL", DEFAULT_OLLAMA_URL)
        self.evaluator_model_name = evaluator_model_name or _env("EVALUATOR", "MODEL", DEFAULT_MODEL)
        self.evaluator_base_url = evaluator_base_url or _env("EVALUATOR", "URL", DEFAULT_OLLAMA_URL)
        self.judge_model_name = judge_model_name or _env("JUDGE", "MODEL", DEFAULT_MODEL)
        self.judge_base_url = judge_base_url or _env("JUDGE", "URL", DEFAULT_OLLAMA_URL)
        self.api_key = api_key
        self.model_kwargs = model_kwargs or {}

    def get_candidate_model(self) -> CandidateModel:
        return LocalCandidateModel(
            self.candidate_model_name,
            base_url=self.candidate_base_url,
            api_key=self.api_key,
            **self.model_kwargs.get("candidate", {}),
        )

    def get_evaluator_model(self) -> EvaluatorModel:
        return LocalEvaluatorModel(
            self.evaluator_model_name,
            base_url=self.evaluator_base_url,
            api_key=self.api_key,
            **self.model_kwargs.get("evaluator", {}),
        )

    def get_judge_model(self) -> JudgeModel:
        return LocalJudgeModel(
            self.judge_model_name,
            base_url=self.judge_base_url,
            api_key=self.api_key,
            **self.model_kwargs.get("judge", {}),
        )

    def get_info(self) -> Dict[str, Any]:
        return {
            "name": "Local",
            "candidate_model": {
                "model_name": self.candidate_model_name,
                "provider": "local",
                "base_url": self.candidate_base_url,
            },
            "evaluator_model": f"local/{self.evaluator_model_name}",
            "judge_model": f"local/{self.judge_model_name}",
        }
