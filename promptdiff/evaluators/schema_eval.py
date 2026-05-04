"""JSON Schema evaluator — validates that the LLM output conforms to a schema."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from promptdiff.evaluators.base import BaseEvaluator

if TYPE_CHECKING:
    from promptdiff.models.result import EvaluatorResult
    from promptdiff.models.suite import SchemaEvaluatorConfig

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_json(text: str) -> str:
    """
    Try to extract a JSON object from the raw LLM output.
    Handles:
      - Raw JSON
      - JSON inside a ```json ... ``` code fence
      - JSON inside a generic ``` ... ``` fence
    """
    # Try code fence first
    match = _JSON_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    # Fall back to the full text
    return text.strip()


class SchemaEvaluator(BaseEvaluator):
    """
    Validates the LLM output against a JSON Schema.

    Automatically strips markdown code fences before attempting to parse.
    Requires the ``jsonschema`` package (installed automatically with promptdiff).

    Config options:
        schema: A dict representing a valid JSON Schema (Draft 7 / Draft 2020-12).
    """

    evaluator_type = "schema"

    async def evaluate(  # type: ignore[override]
        self,
        output: str,
        config: SchemaEvaluatorConfig,
        **kwargs: Any,
    ) -> EvaluatorResult:
        try:
            import jsonschema
        except ImportError:
            return self._error(
                "The 'schema' evaluator requires jsonschema. "
                "Install it with: pip install jsonschema"
            )

        json_str = _extract_json(output)

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as exc:
            return self._fail(
                score=0.0,
                message=f"Output is not valid JSON: {exc}",
                raw_output_preview=output[:200],
            )

        schema = config.schema_
        try:
            jsonschema.validate(instance=parsed, schema=schema)
        except jsonschema.ValidationError as exc:
            return self._fail(
                score=0.0,
                message=f"Schema validation failed: {exc.message}",
                path=list(exc.absolute_path),
                validator=exc.validator,
            )
        except jsonschema.SchemaError as exc:
            return self._error(f"Invalid JSON Schema provided: {exc.message}")

        return self._pass(
            score=1.0,
            message="Output is valid JSON conforming to the given schema.",
            parsed_keys=list(parsed.keys()) if isinstance(parsed, dict) else None,
        )
