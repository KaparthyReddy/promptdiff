"""
Integration tests for PromptRunner.

All LLM calls are intercepted via unittest.mock — no real API keys needed.
These tests validate the full run loop: provider call → cache → evaluators → result.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from promptdiff.core.runner import PromptRunner
from promptdiff.models.result import Verdict
from promptdiff.models.suite import (
    ExactEvaluatorConfig,
    Message,
    ProviderConfig,
    RegexEvaluatorConfig,
    TestCase,
    TestSuite,
)
from promptdiff.providers.base import CompletionResponse


def _make_suite(*cases: TestCase) -> TestSuite:
    return TestSuite(
        name="integration-suite",
        provider=ProviderConfig(name="openai", model="gpt-4o-mini", temperature=0.0),
        cases=list(cases),
    )


def _make_case(case_id: str, response: str, evaluator: object) -> TestCase:
    return TestCase(
        id=case_id,
        messages=[Message(role="user", content="Test question")],
        evaluators=[evaluator],  # type: ignore[list-item]
        timeout=10.0,
        retry=0,
    )


MOCK_RESPONSE = CompletionResponse(
    text="Paris",
    prompt_tokens=10,
    completion_tokens=3,
    model="gpt-4o-mini",
)


@pytest.fixture
def mock_provider() -> AsyncMock:
    return AsyncMock(return_value=MOCK_RESPONSE)


class TestRunnerBasic:
    @pytest.mark.asyncio
    async def test_passing_case(self, mock_provider: AsyncMock) -> None:
        case = _make_case(
            "tc_pass",
            "Paris",
            ExactEvaluatorConfig(type="exact", expected="Paris", contains=True),
        )
        suite = _make_suite(case)

        with patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", mock_provider):
            runner = PromptRunner(suite, use_cache=False)
            result = await runner.run()

        assert result.passed == 1
        assert result.failed == 0
        assert result.results[0].verdict == Verdict.PASS

    @pytest.mark.asyncio
    async def test_failing_case(self, mock_provider: AsyncMock) -> None:
        case = _make_case(
            "tc_fail",
            "Paris",
            ExactEvaluatorConfig(type="exact", expected="London", contains=True),
        )
        suite = _make_suite(case)

        with patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", mock_provider):
            runner = PromptRunner(suite, use_cache=False)
            result = await runner.run()

        assert result.failed == 1
        assert result.results[0].verdict == Verdict.FAIL

    @pytest.mark.asyncio
    async def test_skip_case(self) -> None:
        case = TestCase(
            id="tc_skip",
            messages=[Message(role="user", content="Q")],
            evaluators=[ExactEvaluatorConfig(type="exact", expected="X")],
            skip=True,
            timeout=10.0,
            retry=0,
        )
        suite = _make_suite(case)
        runner = PromptRunner(suite, use_cache=False)
        result = await runner.run()

        assert result.skipped == 1
        assert result.results[0].verdict == Verdict.SKIP

    @pytest.mark.asyncio
    async def test_multiple_cases_concurrent(self, mock_provider: AsyncMock) -> None:
        cases = [
            _make_case(
                f"tc_{i}",
                "Paris",
                ExactEvaluatorConfig(type="exact", expected="Paris", contains=True),
            )
            for i in range(8)
        ]
        suite = _make_suite(*cases)

        with patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", mock_provider):
            runner = PromptRunner(suite, concurrency=4, use_cache=False)
            result = await runner.run()

        assert result.total == 8
        assert result.passed == 8
        assert mock_provider.call_count == 8

    @pytest.mark.asyncio
    async def test_on_result_callback(self, mock_provider: AsyncMock) -> None:
        received: list[object] = []

        case = _make_case(
            "tc_cb",
            "Paris",
            ExactEvaluatorConfig(type="exact", expected="Paris", contains=True),
        )
        suite = _make_suite(case)

        with patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", mock_provider):
            runner = PromptRunner(suite, use_cache=False, on_result=received.append)
            await runner.run()

        assert len(received) == 1

    @pytest.mark.asyncio
    async def test_provider_error_gives_error_verdict(self) -> None:
        boom = AsyncMock(side_effect=RuntimeError("API exploded"))
        case = _make_case(
            "tc_err",
            "",
            ExactEvaluatorConfig(type="exact", expected="X"),
        )
        suite = _make_suite(case)

        with patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", boom):
            runner = PromptRunner(suite, use_cache=False)
            result = await runner.run()

        assert result.errored == 1
        assert result.results[0].verdict == Verdict.ERROR
        assert "API exploded" in result.results[0].failure_reason

    @pytest.mark.asyncio
    async def test_multiple_evaluators_all_must_pass(self, mock_provider: AsyncMock) -> None:
        case = TestCase(
            id="tc_multi_ev",
            messages=[Message(role="user", content="Q")],
            evaluators=[
                ExactEvaluatorConfig(type="exact", expected="Paris", contains=True),
                RegexEvaluatorConfig(type="regex", pattern=r"\d+", match=False),  # no digits
            ],
            timeout=10.0,
            retry=0,
        )
        suite = _make_suite(case)

        # "Paris" contains no digits → both evaluators pass
        with patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", mock_provider):
            runner = PromptRunner(suite, use_cache=False)
            result = await runner.run()

        assert result.passed == 1

    @pytest.mark.asyncio
    async def test_token_counts_propagated(self, mock_provider: AsyncMock) -> None:
        case = _make_case(
            "tc_tokens",
            "Paris",
            ExactEvaluatorConfig(type="exact", expected="Paris", contains=True),
        )
        suite = _make_suite(case)

        with patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", mock_provider):
            runner = PromptRunner(suite, use_cache=False)
            result = await runner.run()

        r = result.results[0]
        assert r.prompt_tokens == 10
        assert r.completion_tokens == 3
        assert r.total_tokens == 13


class TestRunnerCache:
    @pytest.mark.asyncio
    async def test_cache_hit_skips_provider_call(
        self, mock_provider: AsyncMock, tmp_path: object
    ) -> None:
        from promptdiff.core.cache import ResponseCache

        case = _make_case(
            "tc_cache",
            "Paris",
            ExactEvaluatorConfig(type="exact", expected="Paris", contains=True),
        )
        suite = _make_suite(case)

        db_path = tmp_path / "cache.db"  # type: ignore[operator]

        with (
            patch("promptdiff.providers.openai_provider.OpenAIProvider.complete", mock_provider),
            patch("promptdiff.core.runner.ResponseCache", lambda: ResponseCache(db_path=db_path)),
        ):
            runner = PromptRunner(suite, use_cache=True)
            await runner.run()  # first run — populates cache
            await runner.run()  # second run — should hit cache

        # Provider called only once despite two runs
        assert mock_provider.call_count == 1
