"""Abstract base evaluator and auto-discovery registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from promptdiff.models.result import EvaluatorResult, Verdict

if TYPE_CHECKING:
    from promptdiff.models.suite import EvaluatorConfig


class BaseEvaluator(ABC):
    """
    All evaluators must subclass this.

    Subclasses are registered automatically in EvaluatorRegistry by type name.
    """

    evaluator_type: str

    @abstractmethod
    async def evaluate(
        self,
        output: str,
        config: EvaluatorConfig,
        **kwargs: Any,
    ) -> EvaluatorResult:
        """
        Evaluate the LLM ``output`` against the given ``config``.

        Args:
            output: Raw text produced by the LLM.
            config: The evaluator config block from the test case.
            **kwargs: Additional context (e.g. provider for LLM-as-judge).

        Returns:
            An EvaluatorResult with verdict, score, and message.
        """

    def _pass(self, score: float | None = None, message: str = "", **meta: Any) -> EvaluatorResult:
        return EvaluatorResult(
            evaluator_type=self.evaluator_type,
            verdict=Verdict.PASS,
            score=score,
            message=message,
            metadata=meta,
        )

    def _fail(self, score: float | None = None, message: str = "", **meta: Any) -> EvaluatorResult:
        return EvaluatorResult(
            evaluator_type=self.evaluator_type,
            verdict=Verdict.FAIL,
            score=score,
            message=message,
            metadata=meta,
        )

    def _error(self, message: str, **meta: Any) -> EvaluatorResult:
        return EvaluatorResult(
            evaluator_type=self.evaluator_type,
            verdict=Verdict.ERROR,
            message=message,
            metadata=meta,
        )


class EvaluatorRegistry:
    """
    Maps evaluator type names → evaluator instances (singleton per type).

    Built-in evaluators are registered lazily on the first call to ``get()``
    to avoid circular imports at module load time.
    """

    _registry: ClassVar[dict[str, BaseEvaluator]] = {}
    _bootstrapped: ClassVar[bool] = False

    @classmethod
    def _bootstrap(cls) -> None:
        """Register all built-in evaluators on first use (lazy, avoids circular imports)."""
        if cls._bootstrapped:
            return
        cls._bootstrapped = True
        from promptdiff.evaluators.exact import ExactEvaluator
        from promptdiff.evaluators.llm_judge import LLMJudgeEvaluator
        from promptdiff.evaluators.regex_eval import RegexEvaluator
        from promptdiff.evaluators.schema_eval import SchemaEvaluator
        from promptdiff.evaluators.semantic import SemanticEvaluator

        for ev in [
            ExactEvaluator(),
            SemanticEvaluator(),
            RegexEvaluator(),
            SchemaEvaluator(),
            LLMJudgeEvaluator(),
        ]:
            cls._registry[ev.evaluator_type] = ev

    @classmethod
    def register(cls, evaluator: BaseEvaluator) -> None:
        cls._registry[evaluator.evaluator_type] = evaluator

    @classmethod
    def get(cls, type_name: str) -> BaseEvaluator:
        cls._bootstrap()
        if type_name not in cls._registry:
            raise KeyError(
                f"No evaluator registered for type '{type_name}'. "
                f"Available: {list(cls._registry)}"
            )
        return cls._registry[type_name]

    @classmethod
    def available(cls) -> list[str]:
        cls._bootstrap()
        return list(cls._registry.keys())
