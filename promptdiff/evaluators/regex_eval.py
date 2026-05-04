"""Regex evaluator — assert that output matches or does not match a pattern."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from promptdiff.evaluators.base import BaseEvaluator

if TYPE_CHECKING:
    from promptdiff.models.result import EvaluatorResult
    from promptdiff.models.suite import RegexEvaluatorConfig

_FLAG_MAP: dict[str, re.RegexFlag] = {
    "IGNORECASE": re.IGNORECASE,
    "MULTILINE": re.MULTILINE,
    "DOTALL": re.DOTALL,
    "VERBOSE": re.VERBOSE,
    "ASCII": re.ASCII,
}


class RegexEvaluator(BaseEvaluator):
    """
    Passes when the LLM output matches (or does not match) a regex pattern.

    Config options:
        pattern:  Python regex pattern string.
        match:    True  → pattern MUST be found in output.
                  False → pattern must NOT be found (guard against hallucination).
        flags:    List of re flag names, e.g. ["IGNORECASE", "MULTILINE"].
    """

    evaluator_type = "regex"

    async def evaluate(  # type: ignore[override]
        self,
        output: str,
        config: RegexEvaluatorConfig,
        **kwargs: Any,
    ) -> EvaluatorResult:
        flags: re.RegexFlag = re.RegexFlag(0)
        for flag_name in config.flags:
            f = _FLAG_MAP.get(flag_name.upper())
            if f is None:
                return self._error(f"Unknown regex flag: {flag_name!r}")
            flags |= f

        try:
            found = bool(re.search(config.pattern, output, flags))
        except re.error as exc:
            return self._error(f"Invalid regex pattern: {exc}")

        expecting_match = config.match
        passed = found if expecting_match else not found

        if passed:
            return self._pass(
                score=1.0,
                message=(
                    f"Pattern {'found' if expecting_match else 'correctly absent'}: "
                    f"{config.pattern!r}"
                ),
                pattern=config.pattern,
                found=found,
            )

        return self._fail(
            score=0.0,
            message=(
                f"Pattern {'not found (expected match)' if expecting_match else 'found (expected absent)'}: "  # noqa: E501
                f"{config.pattern!r}"
            ),
            pattern=config.pattern,
            found=found,
        )
