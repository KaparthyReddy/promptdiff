"""
JUnit XML reporter — compatible with GitHub Actions, GitLab CI, Jenkins, and pytest-junit.

Produces a <testsuites> document where each promptdiff test case becomes a <testcase>.
Failures and errors are represented as <failure> and <error> child elements.
"""

from __future__ import annotations

from datetime import timezone
from pathlib import Path
import xml.etree.ElementTree as ET

from promptdiff.models.result import SuiteResult, Verdict


class JUnitReporter:
    """
    Renders a SuiteResult as JUnit-compatible XML.

    The output is consumable by any CI system that understands JUnit reports,
    including GitHub Actions test result annotations, GitLab pipelines,
    Jenkins JUnit plugin, and pytest --junitxml.
    """

    def render(self, result: SuiteResult) -> str:
        """Return the full JUnit XML string."""
        root = self._build_tree(result)
        ET.indent(root, space="  ")
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
            root, encoding="unicode", xml_declaration=False
        )

    def write(self, result: SuiteResult, path: Path) -> None:
        """Write the JUnit XML report to a file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(result), encoding="utf-8")

    def _build_tree(self, result: SuiteResult) -> ET.Element:
        testsuites = ET.Element("testsuites")

        ts = ET.SubElement(testsuites, "testsuite")
        ts.set("name", result.suite_name)
        ts.set("tests", str(result.total))
        ts.set("failures", str(result.failed))
        ts.set("errors", str(result.errored))
        ts.set("skipped", str(result.skipped))
        ts.set("time", f"{result.duration_ms / 1000:.3f}")
        ts.set(
            "timestamp",
            result.started_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        )
        ts.set("id", result.run_id)

        # Suite-level properties
        props = ET.SubElement(ts, "properties")
        _prop(props, "suite_version", result.suite_version)
        _prop(props, "total_tokens", str(result.total_tokens))
        _prop(props, "pass_rate", f"{result.pass_rate:.4f}")

        for r in result.results:
            tc = ET.SubElement(ts, "testcase")
            tc.set("name", r.case_id)
            tc.set("classname", result.suite_name)
            tc.set("time", f"{r.duration_ms / 1000:.3f}")

            if r.description:
                tc.set("description", r.description)

            # Properties
            tc_props = ET.SubElement(tc, "properties")
            _prop(tc_props, "provider", r.provider_name)
            _prop(tc_props, "model", r.model_name)
            _prop(tc_props, "tokens", str(r.total_tokens))
            _prop(tc_props, "cached", "true" if r.cached else "false")
            if r.tags:
                _prop(tc_props, "tags", ",".join(r.tags))

            if r.verdict == Verdict.SKIP:
                ET.SubElement(tc, "skipped")

            elif r.verdict == Verdict.FAIL:
                failure = ET.SubElement(tc, "failure")
                failure.set("type", "AssertionError")
                failure.set("message", r.failure_reason[:200])
                failure.text = _failure_body(r)

            elif r.verdict == Verdict.ERROR:
                error = ET.SubElement(tc, "error")
                error.set("type", r.error or "RuntimeError")
                error.set("message", r.failure_reason[:200])
                error.text = _failure_body(r)

            # Always attach raw output as system-out for debugging
            if r.raw_output:
                sysout = ET.SubElement(tc, "system-out")
                sysout.text = r.raw_output[:4000]  # cap to avoid huge files

        return testsuites


def _prop(parent: ET.Element, name: str, value: str) -> ET.Element:
    el = ET.SubElement(parent, "property")
    el.set("name", name)
    el.set("value", value)
    return el


def _failure_body(r: object) -> str:
    lines = [f"case_id: {r.case_id}"]  # type: ignore[attr-defined]
    lines.append(f"verdict: {r.verdict.value}")  # type: ignore[attr-defined]
    if r.failure_reason:  # type: ignore[attr-defined]
        lines.append(f"reason: {r.failure_reason}")  # type: ignore[attr-defined]
    lines.extend(
        f"  [{ev.evaluator_type}] {ev.message}"
        for ev in r.evaluator_results  # type: ignore[attr-defined]
        if ev.verdict.value != "pass"
    )
    if r.raw_output:  # type: ignore[attr-defined]
        lines.append(f"\noutput:\n{r.raw_output[:800]}")  # type: ignore[attr-defined]
    return "\n".join(lines)
