"""LLM-as-judge evaluator — uses an LLM to score output against natural language criteria."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from promptdiff.evaluators.base import BaseEvaluator

if TYPE_CHECKING:
    from promptdiff.models.result import EvaluatorResult
    from promptdiff.models.suite import LLMJudgeEvaluatorConfig, ProviderConfig

_JUDGE_SYSTEM_PROMPT = """\
You are an impartial LLM output evaluator. You will be given:
1. A set of criteria the output must satisfy.
2. The actual output produced by an LLM.

Your task: evaluate how well the output satisfies each criterion.

Respond with ONLY a JSON object in this exact format (no markdown, no explanation):
{
  "score": <float between 0.0 and 1.0>,
  "passed": <true|false>,
  "reasoning": "<one concise sentence explaining the score>"
}

Scoring guidance:
  1.0 = Fully satisfies all criteria
  0.8 = Satisfies most criteria with minor gaps
  0.6 = Partially satisfies criteria
  0.4 = Minimally satisfies criteria
  0.2 = Barely addresses criteria
  0.0 = Does not satisfy criteria at all
"""

_JUDGE_USER_TEMPLATE = """\
## Criteria
{criteria}

## Output to evaluate
{output}
"""

_JSON_RE = re.compile(r"\{[\s\S]*\}")


class LLMJudgeEvaluator(BaseEvaluator):
    """
    Uses a second LLM call to evaluate the output against natural language criteria.

    The judge produces a 0.0-1.0 score with a one-sentence rationale.
    By default, uses the same provider as the test suite. Override per-case
    with ``judge_provider`` in the evaluator config.

    Config options:
        criteria:        Natural language description of what the output must do/not do.
        pass_threshold:  Minimum score to pass (default 0.80).
        judge_provider:  Optional ProviderConfig override for the judge call.
    """

    evaluator_type = "llm_judge"

    async def evaluate(  # type: ignore[override]
        self,
        output: str,
        config: LLMJudgeEvaluatorConfig,
        provider: ProviderConfig | None = None,
        **kwargs: Any,
    ) -> EvaluatorResult:
        from promptdiff.providers.base import ProviderRegistry

        judge_provider_cfg = config.judge_provider or provider
        if judge_provider_cfg is None:
            return self._error(
                "LLMJudgeEvaluator requires a provider config. "
                "Set judge_provider in the evaluator config or pass the suite's provider."
            )

        judge = ProviderRegistry.get(judge_provider_cfg.name)
        user_msg = _JUDGE_USER_TEMPLATE.format(
            criteria=config.criteria.strip(),
            output=output.strip(),
        )

        try:
            response = await judge.complete(
                messages=[{"role": "user", "content": user_msg}],
                system=_JUDGE_SYSTEM_PROMPT,
                config=judge_provider_cfg,
            )
            raw_text = response.text
        except Exception as exc:
            return self._error(f"Judge provider call failed: {exc}")

        # Parse the JSON response
        match = _JSON_RE.search(raw_text)
        if not match:
            return self._error(
                f"Judge did not return valid JSON. Raw response: {raw_text[:300]}"
            )

        try:
            data = json.loads(match.group())
            score = float(data["score"])
            reasoning = str(data.get("reasoning", ""))
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            return self._error(f"Could not parse judge response: {exc}. Raw: {raw_text[:300]}")

        score = max(0.0, min(1.0, score))
        passed = score >= config.pass_threshold

        if passed:
            return self._pass(
                score=score,
                message=f"Score {score:.2f} ≥ {config.pass_threshold:.2f}. {reasoning}",
                threshold=config.pass_threshold,
                reasoning=reasoning,
            )
        return self._fail(
            score=score,
            message=f"Score {score:.2f} < {config.pass_threshold:.2f}. {reasoning}",
            threshold=config.pass_threshold,
            reasoning=reasoning,
        )
