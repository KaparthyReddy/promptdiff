"""Exact-match evaluator — string contains or full equality."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from promptdiff.evaluators.base import BaseEvaluator

if TYPE_CHECKING:
    from promptdiff.models.result import EvaluatorResult
    from promptdiff.models.suite import ExactEvaluatorConfig


class ExactEvaluator(BaseEvaluator):
    """
    Passes when the LLM output exactly matches (or contains) the expected string.

    Config options:
        expected:         The expected string.
        contains:         If True, checks substring presence instead of full equality.
        case_sensitive:   Default True. Set False for case-insensitive comparison.
        strip_whitespace: Strip leading/trailing whitespace before comparing.
    """

    evaluator_type = "exact"

    async def evaluate(  # type: ignore[override]
        self,
        output: str,
        config: ExactEvaluatorConfig,
        **kwargs: Any,
    ) -> EvaluatorResult:
        candidate = output
        expected = config.expected

        if config.strip_whitespace:
            candidate = candidate.strip()
            expected = expected.strip()

        if not config.case_sensitive:
            candidate = candidate.lower()
            expected = expected.lower()

        if config.contains:
            passed = expected in candidate
            mode = "contains"
        else:
            passed = candidate == expected
            mode = "equals"

        if passed:
            return self._pass(
                score=1.0,
                message=f"Output {mode} expected string.",
                mode=mode,
            )

        # Build a helpful diff snippet
        _prev = 120
        preview_out = output[:_prev] + ("…" if len(output) > _prev else "")
        preview_exp = config.expected[:_prev] + ("…" if len(config.expected) > _prev else "")
        return self._fail(
            score=0.0,
            message=f"Expected ({mode}): {preview_exp!r}\nGot: {preview_out!r}",
            mode=mode,
        )
