"""Unit tests for Pydantic models (suite, result, baseline)."""

from __future__ import annotations

from pydantic import ValidationError
import pytest

from promptdiff.models.result import SuiteResult
from promptdiff.models.suite import (
    ExactEvaluatorConfig,
    Message,
    ProviderConfig,
    SuiteDefaults,
)
from promptdiff.models.suite import (
    TestCase as PdTestCase,
)
from promptdiff.models.suite import (
    TestSuite as PdTestSuite,
)


class TestMessage:
    def test_valid_roles(self) -> None:
        for role in ("user", "assistant", "system"):
            m = Message(role=role, content="hello")
            assert m.role == role

    def test_empty_content_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Message(role="user", content="")

    def test_invalid_role_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Message(role="robot", content="hello")  # type: ignore[arg-type]


class TestProviderConfig:
    def test_defaults(self) -> None:
        p = ProviderConfig()
        assert p.name == "openai"
        assert p.temperature == 0.0

    def test_temperature_bounds(self) -> None:
        with pytest.raises(ValidationError):
            ProviderConfig(temperature=2.5)
        with pytest.raises(ValidationError):
            ProviderConfig(temperature=-0.1)

    def test_unknown_provider_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ProviderConfig(name="unknown")  # type: ignore[arg-type]


class TestPdTestCase:
    def test_last_message_must_be_user(self) -> None:
        with pytest.raises(ValidationError, match="Last message"):
            PdTestCase(
                id="tc_x",
                messages=[
                    Message(role="user", content="Hi"),
                    Message(role="assistant", content="Hello"),
                ],
                timeout=10.0,
                retry=0,
            )

    def test_invalid_id_characters(self) -> None:
        with pytest.raises(ValidationError):
            PdTestCase(
                id="tc with spaces",
                messages=[Message(role="user", content="hello")],
                timeout=10.0,
                retry=0,
            )

    def test_skip_flag(self, simple_case: PdTestCase) -> None:
        skipped = simple_case.model_copy(update={"skip": True})
        assert skipped.skip is True


class TestPdTestSuite:
    def test_duplicate_ids_rejected(self, default_provider: ProviderConfig) -> None:
        cases = [
            PdTestCase(
                id="tc_dup",
                messages=[Message(role="user", content="Q1")],
                timeout=10.0,
                retry=0,
            ),
            PdTestCase(
                id="tc_dup",
                messages=[Message(role="user", content="Q2")],
                timeout=10.0,
                retry=0,
            ),
        ]
        with pytest.raises(ValidationError, match="Duplicate"):
            PdTestSuite(name="dup-suite", provider=default_provider, cases=cases)

    def test_defaults_merged_into_cases(self, default_provider: ProviderConfig) -> None:
        case = PdTestCase(
            id="tc_1",
            messages=[Message(role="user", content="Q")],
        )
        suite = PdTestSuite(
            name="s",
            provider=default_provider,
            defaults=SuiteDefaults(
                evaluators=[ExactEvaluatorConfig(type="exact", expected="X")],
                timeout=99.0,
                retry=3,
            ),
            cases=[case],
        )
        assert suite.cases[0].timeout == 99.0
        assert suite.cases[0].retry == 3
        assert len(suite.cases[0].evaluators) == 1

    def test_filter_by_tags(self, multi_case_suite: PdTestSuite) -> None:
        for i, c in enumerate(multi_case_suite.cases):
            c.tags = ["even" if i % 2 == 0 else "odd"]
        even_suite = multi_case_suite.filter_by_tags(["even"])
        assert all("even" in c.tags for c in even_suite.cases)

    def test_from_yaml(self, tmp_suite_file: object) -> None:
        suite = PdTestSuite.from_yaml(tmp_suite_file)  # type: ignore[arg-type]
        assert suite.name == "test-suite"
        assert len(suite.cases) == 1

    def test_from_yaml_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            PdTestSuite.from_yaml("/nonexistent/path/suite.yaml")


class TestSuiteResult:
    def test_computed_fields(self, passing_result: SuiteResult) -> None:
        assert passing_result.passed == 1
        assert passing_result.failed == 0
        assert passing_result.pass_rate == 1.0

    def test_exit_code_pass(self, passing_result: SuiteResult) -> None:
        assert passing_result.exit_code() == 0

    def test_exit_code_fail(self, failing_result: SuiteResult) -> None:
        assert failing_result.exit_code() == 1

    def test_total_tokens(self, passing_result: SuiteResult) -> None:
        assert passing_result.total_tokens == 20

    def test_failures_property(self, failing_result: SuiteResult) -> None:
        assert len(failing_result.failures) == 1
        assert failing_result.failures[0].case_id == "tc_001"
