"""Pydantic models representing a promptdiff test suite (parsed from YAML)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
import yaml

# ── Provider ───────────────────────────────────────────────────────────────────

class ProviderConfig(BaseModel):
    """LLM provider + model settings."""

    name: Literal["openai", "anthropic", "gemini", "ollama"] = "openai"
    model: str = "gpt-4o-mini"
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.0
    max_tokens: Annotated[int, Field(ge=1, le=131_072)] = 512
    top_p: float = 1.0
    extra: dict[str, Any] = Field(default_factory=dict)


# ── Messages ───────────────────────────────────────────────────────────────────

class Message(BaseModel):
    """A single chat message."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


# ── Evaluators ─────────────────────────────────────────────────────────────────

class ExactEvaluatorConfig(BaseModel):
    type: Literal["exact"]
    expected: str
    case_sensitive: bool = True
    contains: bool = False        # True → expected is a substring, not full match
    strip_whitespace: bool = True


class SemanticEvaluatorConfig(BaseModel):
    type: Literal["semantic"]
    expected: str
    threshold: Annotated[float, Field(ge=0.0, le=1.0)] = 0.80
    model: str = "all-MiniLM-L6-v2"


class RegexEvaluatorConfig(BaseModel):
    type: Literal["regex"]
    pattern: str
    match: bool = True            # True → pattern must match; False → must NOT match
    flags: list[str] = Field(default_factory=list)  # e.g. ["IGNORECASE"]


class SchemaEvaluatorConfig(BaseModel):
    type: Literal["schema"]
    schema_: dict[str, Any] = Field(alias="schema")

    model_config = {"populate_by_name": True}


class LLMJudgeEvaluatorConfig(BaseModel):
    type: Literal["llm_judge"]
    criteria: str = Field(min_length=10)
    pass_threshold: Annotated[float, Field(ge=0.0, le=1.0)] = 0.80
    judge_provider: ProviderConfig | None = None  # defaults to suite provider


EvaluatorConfig = (
    ExactEvaluatorConfig
    | SemanticEvaluatorConfig
    | RegexEvaluatorConfig
    | SchemaEvaluatorConfig
    | LLMJudgeEvaluatorConfig
)


# ── Defaults ───────────────────────────────────────────────────────────────────

class SuiteDefaults(BaseModel):
    """Default settings applied to every case unless overridden."""

    evaluators: list[EvaluatorConfig] = Field(default_factory=list)
    timeout: float = 30.0
    retry: int = 2
    tags: list[str] = Field(default_factory=list)


# ── Test Case ──────────────────────────────────────────────────────────────────

class TestCase(BaseModel):
    """A single test case in the suite."""

    id: str = Field(pattern=r"^[a-zA-Z0-9_\-]+$")
    description: str = ""
    system: str | None = None        # per-case system prompt override
    messages: list[Message] = Field(min_length=1)
    provider: ProviderConfig | None = None  # per-case provider override
    evaluators: list[EvaluatorConfig] = Field(default_factory=list)
    timeout: float | None = None
    retry: int | None = None
    tags: list[str] = Field(default_factory=list)
    skip: bool = False

    @field_validator("messages")
    @classmethod
    def last_message_must_be_user(cls, v: list[Message]) -> list[Message]:
        if v and v[-1].role != "user":
            raise ValueError("Last message in a test case must have role='user'.")
        return v


# ── Suite ──────────────────────────────────────────────────────────────────────

class TestSuite(BaseModel):
    """Top-level test suite, typically loaded from a YAML file."""

    name: str
    version: str = "1.0"
    description: str = ""
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    defaults: SuiteDefaults = Field(default_factory=SuiteDefaults)
    cases: list[TestCase] = Field(min_length=1)

    # Internal: path this suite was loaded from (set after parsing)
    _source_path: Path | None = None

    @model_validator(mode="after")
    def validate_unique_ids(self) -> TestSuite:
        ids = [c.id for c in self.cases]
        if len(ids) != len(set(ids)):
            dupes = [i for i in ids if ids.count(i) > 1]
            raise ValueError(f"Duplicate case IDs: {list(set(dupes))}")
        return self

    @model_validator(mode="after")
    def merge_defaults(self) -> TestSuite:
        """
        For each case, fill in missing evaluators/timeout/retry from suite defaults.
        """
        for case in self.cases:
            if not case.evaluators and self.defaults.evaluators:
                case.evaluators = list(self.defaults.evaluators)
            if case.timeout is None:
                case.timeout = self.defaults.timeout
            if case.retry is None:
                case.retry = self.defaults.retry
            if not case.tags:
                case.tags = list(self.defaults.tags)
        return self

    def resolve_provider(self, case: TestCase) -> ProviderConfig:
        """Return the effective provider for a given test case."""
        return case.provider or self.provider

    @classmethod
    def from_yaml(cls, path: str | Path) -> TestSuite:
        """Load and validate a suite from a YAML file."""
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Suite file not found: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        suite = cls.model_validate(raw)
        suite._source_path = p
        return suite

    def filter_by_tags(self, tags: list[str]) -> TestSuite:
        """Return a copy of the suite containing only cases matching any given tag."""
        filtered = [c for c in self.cases if any(t in c.tags for t in tags)]
        return self.model_copy(update={"cases": filtered})

    def filter_by_ids(self, ids: list[str]) -> TestSuite:
        """Return a copy containing only the specified case IDs."""
        filtered = [c for c in self.cases if c.id in ids]
        return self.model_copy(update={"cases": filtered})
