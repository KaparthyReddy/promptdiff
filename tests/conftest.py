"""Shared pytest fixtures for all test layers."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptdiff.models.result import EvaluatorResult, SuiteResult, TestResult, Verdict
from promptdiff.models.suite import (
    ExactEvaluatorConfig,
    Message,
    ProviderConfig,
    TestCase,
    TestSuite,
)
from promptdiff.providers.base import CompletionResponse

# ── Provider config helpers ────────────────────────────────────────────────────

@pytest.fixture
def default_provider() -> ProviderConfig:
    return ProviderConfig(name="openai", model="gpt-4o-mini", temperature=0.0)


@pytest.fixture
def mock_completion() -> CompletionResponse:
    return CompletionResponse(
        text="Paris",
        prompt_tokens=10,
        completion_tokens=5,
        model="gpt-4o-mini",
    )


# ── Suite / case helpers ───────────────────────────────────────────────────────

@pytest.fixture
def simple_case() -> TestCase:
    return TestCase(
        id="tc_001",
        description="Basic test case",
        messages=[Message(role="user", content="What is the capital of France?")],
        evaluators=[
            ExactEvaluatorConfig(type="exact", expected="Paris", contains=True),
        ],
        timeout=10.0,
        retry=0,
    )


@pytest.fixture
def simple_suite(simple_case: TestCase, default_provider: ProviderConfig) -> TestSuite:
    return TestSuite(
        name="test-suite",
        version="1.0",
        provider=default_provider,
        cases=[simple_case],
    )


@pytest.fixture
def multi_case_suite(default_provider: ProviderConfig) -> TestSuite:
    cases = [
        TestCase(
            id=f"tc_{i:03d}",
            messages=[Message(role="user", content=f"Question {i}")],
            evaluators=[
                ExactEvaluatorConfig(type="exact", expected=f"Answer {i}", contains=True)
            ],
            timeout=10.0,
            retry=0,
        )
        for i in range(5)
    ]
    return TestSuite(name="multi-suite", provider=default_provider, cases=cases)


# ── Result helpers ─────────────────────────────────────────────────────────────

@pytest.fixture
def passing_result(simple_suite: TestSuite) -> SuiteResult:
    from datetime import datetime, timezone
    import uuid

    return SuiteResult(
        suite_name=simple_suite.name,
        suite_version=simple_suite.version,
        run_id=str(uuid.uuid4()),
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
        results=[
            TestResult(
                case_id="tc_001",
                verdict=Verdict.PASS,
                raw_output="Paris is the capital of France.",
                evaluator_results=[
                    EvaluatorResult(
                        evaluator_type="exact",
                        verdict=Verdict.PASS,
                        score=1.0,
                        message="Contains expected string.",
                    )
                ],
                duration_ms=120.0,
                provider_name="openai",
                model_name="gpt-4o-mini",
                prompt_tokens=12,
                completion_tokens=8,
            )
        ],
    )


@pytest.fixture
def failing_result(simple_suite: TestSuite) -> SuiteResult:
    from datetime import datetime, timezone
    import uuid

    return SuiteResult(
        suite_name=simple_suite.name,
        suite_version=simple_suite.version,
        run_id=str(uuid.uuid4()),
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
        results=[
            TestResult(
                case_id="tc_001",
                verdict=Verdict.FAIL,
                raw_output="London is the capital of the UK.",
                failure_reason="Expected 'Paris' not found in output.",
                evaluator_results=[
                    EvaluatorResult(
                        evaluator_type="exact",
                        verdict=Verdict.FAIL,
                        score=0.0,
                        message=(
                            "Expected (contains): 'Paris'"
                            "\nGot: 'London is the capital of the UK.'"
                        ),
                    )
                ],
                duration_ms=95.0,
                provider_name="openai",
                model_name="gpt-4o-mini",
                prompt_tokens=12,
                completion_tokens=12,
            )
        ],
    )


# ── Filesystem helpers ─────────────────────────────────────────────────────────

@pytest.fixture
def tmp_suite_file(tmp_path: Path, simple_suite: TestSuite) -> Path:
    """Write a simple suite to a temp YAML file and return its path."""
    import yaml

    content = {
        "name": simple_suite.name,
        "version": simple_suite.version,
        "provider": simple_suite.provider.model_dump(),
        "cases": [
            {
                "id": simple_suite.cases[0].id,
                "description": simple_suite.cases[0].description,
                "messages": [
                    {"role": m.role, "content": m.content}
                    for m in simple_suite.cases[0].messages
                ],
                "evaluators": [{"type": "exact", "expected": "Paris", "contains": True}],
            }
        ],
    }
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.dump(content), encoding="utf-8")
    return path
