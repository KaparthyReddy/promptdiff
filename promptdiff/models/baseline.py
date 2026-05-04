"""Models for baseline persistence and comparison."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class BaselineEntry(BaseModel):
    """Snapshot of a single test case output."""

    case_id: str
    raw_output: str
    verdict: str
    score: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_name: str = ""
    provider_name: str = ""


class Baseline(BaseModel):
    """A saved baseline: collection of case outputs at a given point in time."""

    tag: str
    suite_name: str
    suite_version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    entries: dict[str, BaselineEntry] = Field(default_factory=dict)
    notes: str = ""

    def get(self, case_id: str) -> BaselineEntry | None:
        return self.entries.get(case_id)

    def case_ids(self) -> set[str]:
        return set(self.entries.keys())


class DiffEntry(BaseModel):
    """Difference between baseline and current output for one case."""

    case_id: str
    baseline_output: str
    current_output: str
    baseline_verdict: str
    current_verdict: str
    semantic_similarity: float | None = None    # if semantic module available
    regression: bool = False                    # True if was PASS, now FAIL
    improvement: bool = False                   # True if was FAIL, now PASS
    changed: bool = False                       # output changed but verdict same


class BaselineDiff(BaseModel):
    """Full diff report between a baseline and current results."""

    baseline_tag: str
    suite_name: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    entries: list[DiffEntry] = Field(default_factory=list)
    new_cases: list[str] = Field(default_factory=list)    # in current but not baseline
    removed_cases: list[str] = Field(default_factory=list)  # in baseline but not current

    @property
    def regressions(self) -> list[DiffEntry]:
        return [e for e in self.entries if e.regression]

    @property
    def improvements(self) -> list[DiffEntry]:
        return [e for e in self.entries if e.improvement]

    @property
    def changed(self) -> list[DiffEntry]:
        return [e for e in self.entries if e.changed]
