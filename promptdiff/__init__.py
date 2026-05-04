"""
promptdiff — Prompt regression testing for LLM applications.

Like pytest, but for prompts. Define test suites in YAML, run them against
any LLM provider, and get semantic diffs between prompt versions.

Basic usage::

    import asyncio
    from promptdiff import PromptRunner, TestSuite

    suite = TestSuite.from_yaml("my_suite.yaml")

    async def main():
        runner = PromptRunner(suite)
        result = await runner.run()
        print(f"Passed: {result.passed}/{result.total}")

    asyncio.run(main())
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "you@example.com"
__license__ = "MIT"

from promptdiff.core.runner import PromptRunner
from promptdiff.models.result import SuiteResult, TestResult
from promptdiff.models.suite import Message, TestCase, TestSuite

__all__ = [
    "Message",
    "PromptRunner",
    "SuiteResult",
    "TestCase",
    "TestResult",
    "TestSuite",
    "__version__",
]
