"""JSON reporter — machine-readable output for CI/CD pipelines and downstream tooling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from promptdiff.models.result import SuiteResult


class JSONReporter:
    """
    Serialises a SuiteResult to JSON.

    The schema is stable and versioned — downstream tools can rely on it.
    All datetimes are ISO-8601 UTC strings. Enums are serialised as strings.

    Schema version: 1
    """

    SCHEMA_VERSION = 1

    def render(self, result: SuiteResult, indent: int = 2) -> str:
        """Return the full JSON string."""
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            **result.model_dump(mode="json"),
        }
        return json.dumps(payload, indent=indent, ensure_ascii=False, default=str)

    def write(self, result: SuiteResult, path: Path, indent: int = 2) -> None:
        """Write the JSON report to a file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(result, indent=indent), encoding="utf-8")

    def summary(self, result: SuiteResult) -> str:
        """
        Return a compact one-line JSON summary suitable for logging.

        Example::

            {"suite": "my-suite", "passed": 8, "failed": 1, "total": 9, "pass_rate": 0.889}
        """
        return json.dumps(
            {
                "suite": result.suite_name,
                "run_id": result.run_id,
                "passed": result.passed,
                "failed": result.failed,
                "errored": result.errored,
                "skipped": result.skipped,
                "total": result.total,
                "pass_rate": round(result.pass_rate, 4),
                "duration_ms": round(result.duration_ms, 1),
                "total_tokens": result.total_tokens,
            },
            ensure_ascii=False,
        )
