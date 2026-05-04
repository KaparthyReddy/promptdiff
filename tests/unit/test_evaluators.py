"""Unit tests for all evaluators — no LLM calls, no network."""

from __future__ import annotations

import pytest

from promptdiff.evaluators.exact import ExactEvaluator
from promptdiff.evaluators.regex_eval import RegexEvaluator
from promptdiff.evaluators.schema_eval import SchemaEvaluator
from promptdiff.models.result import Verdict
from promptdiff.models.suite import (
    ExactEvaluatorConfig,
    RegexEvaluatorConfig,
    SchemaEvaluatorConfig,
)

# ── ExactEvaluator ─────────────────────────────────────────────────────────────


class TestExactEvaluator:
    @pytest.fixture(autouse=True)
    def ev(self) -> ExactEvaluator:
        return ExactEvaluator()

    @pytest.mark.asyncio
    async def test_full_match_passes(self, ev: ExactEvaluator) -> None:
        cfg = ExactEvaluatorConfig(type="exact", expected="Paris", contains=False)
        result = await ev.evaluate("Paris", cfg)
        assert result.verdict == Verdict.PASS
        assert result.score == 1.0

    @pytest.mark.asyncio
    async def test_full_match_fails_on_partial(self, ev: ExactEvaluator) -> None:
        cfg = ExactEvaluatorConfig(type="exact", expected="Paris", contains=False)
        result = await ev.evaluate("Paris is the capital of France", cfg)
        assert result.verdict == Verdict.FAIL

    @pytest.mark.asyncio
    async def test_contains_passes(self, ev: ExactEvaluator) -> None:
        cfg = ExactEvaluatorConfig(type="exact", expected="Paris", contains=True)
        result = await ev.evaluate("The answer is Paris, obviously.", cfg)
        assert result.verdict == Verdict.PASS

    @pytest.mark.asyncio
    async def test_contains_fails_when_absent(self, ev: ExactEvaluator) -> None:
        cfg = ExactEvaluatorConfig(type="exact", expected="Paris", contains=True)
        result = await ev.evaluate("London is a great city.", cfg)
        assert result.verdict == Verdict.FAIL
        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_case_insensitive(self, ev: ExactEvaluator) -> None:
        cfg = ExactEvaluatorConfig(
            type="exact", expected="paris", contains=True, case_sensitive=False
        )
        result = await ev.evaluate("PARIS is beautiful", cfg)
        assert result.verdict == Verdict.PASS

    @pytest.mark.asyncio
    async def test_strip_whitespace(self, ev: ExactEvaluator) -> None:
        cfg = ExactEvaluatorConfig(
            type="exact", expected="Paris", contains=False, strip_whitespace=True
        )
        result = await ev.evaluate("  Paris  ", cfg)
        assert result.verdict == Verdict.PASS


# ── RegexEvaluator ─────────────────────────────────────────────────────────────


class TestRegexEvaluator:
    @pytest.fixture(autouse=True)
    def ev(self) -> RegexEvaluator:
        return RegexEvaluator()

    @pytest.mark.asyncio
    async def test_match_true_passes(self, ev: RegexEvaluator) -> None:
        cfg = RegexEvaluatorConfig(type="regex", pattern=r"\d{4}", match=True)
        result = await ev.evaluate("Order #2024 confirmed", cfg)
        assert result.verdict == Verdict.PASS

    @pytest.mark.asyncio
    async def test_match_true_fails_when_absent(self, ev: RegexEvaluator) -> None:
        cfg = RegexEvaluatorConfig(type="regex", pattern=r"\d{4}", match=True)
        result = await ev.evaluate("No numbers here.", cfg)
        assert result.verdict == Verdict.FAIL

    @pytest.mark.asyncio
    async def test_match_false_passes_when_absent(self, ev: RegexEvaluator) -> None:
        cfg = RegexEvaluatorConfig(type="regex", pattern=r"https?://", match=False)
        result = await ev.evaluate("Here is some text without a URL.", cfg)
        assert result.verdict == Verdict.PASS

    @pytest.mark.asyncio
    async def test_match_false_fails_when_present(self, ev: RegexEvaluator) -> None:
        cfg = RegexEvaluatorConfig(type="regex", pattern=r"https?://", match=False)
        result = await ev.evaluate("Visit https://example.com for info.", cfg)
        assert result.verdict == Verdict.FAIL

    @pytest.mark.asyncio
    async def test_invalid_regex_returns_error(self, ev: RegexEvaluator) -> None:
        cfg = RegexEvaluatorConfig(type="regex", pattern=r"[invalid(", match=True)
        result = await ev.evaluate("anything", cfg)
        assert result.verdict == Verdict.ERROR

    @pytest.mark.asyncio
    async def test_ignorecase_flag(self, ev: RegexEvaluator) -> None:
        cfg = RegexEvaluatorConfig(type="regex", pattern=r"paris", match=True, flags=["IGNORECASE"])
        result = await ev.evaluate("PARIS is great", cfg)
        assert result.verdict == Verdict.PASS


# ── SchemaEvaluator ────────────────────────────────────────────────────────────


class TestSchemaEvaluator:
    @pytest.fixture(autouse=True)
    def ev(self) -> SchemaEvaluator:
        return SchemaEvaluator()

    @pytest.mark.asyncio
    async def test_valid_json_passes(self, ev: SchemaEvaluator) -> None:
        cfg = SchemaEvaluatorConfig(
            **{
                "type": "schema",
                "schema": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {"name": {"type": "string"}},
                },
            }
        )
        result = await ev.evaluate('{"name": "Alice"}', cfg)
        assert result.verdict == Verdict.PASS

    @pytest.mark.asyncio
    async def test_invalid_json_fails(self, ev: SchemaEvaluator) -> None:
        cfg = SchemaEvaluatorConfig(
            **{
                "type": "schema",
                "schema": {"type": "object"},
            }
        )
        result = await ev.evaluate("this is not json", cfg)
        assert result.verdict == Verdict.FAIL

    @pytest.mark.asyncio
    async def test_schema_violation_fails(self, ev: SchemaEvaluator) -> None:
        cfg = SchemaEvaluatorConfig(
            **{
                "type": "schema",
                "schema": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {"name": {"type": "string"}},
                },
            }
        )
        result = await ev.evaluate('{"age": 30}', cfg)
        assert result.verdict == Verdict.FAIL
        assert "name" in result.message.lower()

    @pytest.mark.asyncio
    async def test_strips_json_fence(self, ev: SchemaEvaluator) -> None:
        cfg = SchemaEvaluatorConfig(
            **{
                "type": "schema",
                "schema": {"type": "object", "properties": {"x": {"type": "integer"}}},
            }
        )
        output = '```json\n{"x": 42}\n```'
        result = await ev.evaluate(output, cfg)
        assert result.verdict == Verdict.PASS
