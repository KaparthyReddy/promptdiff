"""Result models produced by the test runner."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, computed_field


class Verdict(str, Enum):
    PASS = "pass"  # noqa: S105
    FAIL = "fail"
    ERROR = "error"   # evaluator or provider threw an exception
    SKIP = "skip"


class EvaluatorResult(BaseModel):
    """Result from a single evaluator on a single test case."""

    evaluator_type: str
    verdict: Verdict
    score: float | None = None          # numeric score where applicable (0.0-1.0)
    threshold: float | None = None
    message: str = ""                   # human-readable pass/fail detail
    metadata: dict[str, Any] = Field(default_factory=dict)


class TestResult(BaseModel):
    """Result for a single test case."""

    case_id: str
    description: str = ""
    verdict: Verdict
    raw_output: str                     # raw LLM response text
    evaluator_results: list[EvaluatorResult] = Field(default_factory=list)
    failure_reason: str = ""            # populated on FAIL/ERROR
    duration_ms: float = 0.0
    provider_name: str = ""
    model_name: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    tags: list[str] = Field(default_factory=list)
    error: str | None = None            # exception info on ERROR verdict

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return self.verdict == Verdict.PASS

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed(self) -> bool:
        return self.verdict == Verdict.FAIL

    @computed_field  # type: ignore[prop-decorator]
    @property
    def errored(self) -> bool:
        return self.verdict == Verdict.ERROR


class SuiteResult(BaseModel):
    """Aggregated result for an entire test suite run."""

    suite_name: str
    suite_version: str
    run_id: str                         # uuid4 for this specific run
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    results: list[TestResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> int:
        return len(self.results)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.PASS)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.FAIL)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def errored(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.ERROR)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.SKIP)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.passed / self.total

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failures(self) -> list[TestResult]:
        return [r for r in self.results if r.verdict in {Verdict.FAIL, Verdict.ERROR}]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_ms(self) -> float:
        if self.finished_at is None:
            return 0.0
        delta = self.finished_at - self.started_at
        return delta.total_seconds() * 1000

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.results)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_cost_usd(self) -> float | None:
        """Rough cost estimate — None if any result lacks token counts."""
        if any(r.total_tokens == 0 for r in self.results):
            return None
        # Very rough heuristic — proper pricing lives in providers
        return self.total_tokens * 0.000_002

    def exit_code(self) -> int:
        """Return 0 if all passed, 1 if any failed/errored (suitable for CI)."""
        return 0 if self.failed == 0 and self.errored == 0 else 1
