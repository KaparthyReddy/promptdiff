"""
Async, concurrent test runner — the core of promptdiff.

Executes all test cases in a suite using a semaphore-limited worker pool,
runs all evaluators per case, manages the response cache, and returns a
fully populated SuiteResult.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timezone
import time
from typing import Any
import uuid

from promptdiff.config import get_settings
from promptdiff.core.cache import ResponseCache
from promptdiff.evaluators.base import EvaluatorRegistry
from promptdiff.models.result import EvaluatorResult, SuiteResult, TestResult, Verdict
from promptdiff.models.suite import EvaluatorConfig, TestCase, TestSuite
from promptdiff.providers.base import ProviderRegistry


class PromptRunner:
    """
    Runs a TestSuite and returns a SuiteResult.

    Args:
        suite:       The parsed TestSuite to execute.
        concurrency: Max parallel workers (defaults to PD_CONCURRENCY env var).
        use_cache:   Whether to read/write the response cache.
        on_result:   Optional callback invoked after each TestResult is produced.
                     Signature: ``(result: TestResult) -> None``.
    """

    def __init__(
        self,
        suite: TestSuite,
        concurrency: int | None = None,
        use_cache: bool = True,
        on_result: Callable[[TestResult], None] | None = None,
    ) -> None:
        self.suite = suite
        self.concurrency = concurrency or get_settings().concurrency
        self.use_cache = use_cache and get_settings().cache_enabled
        self.on_result = on_result

    async def run(self) -> SuiteResult:
        """Execute all non-skipped test cases and return aggregated results."""
        run_id = str(uuid.uuid4())
        suite_result = SuiteResult(
            suite_name=self.suite.name,
            suite_version=self.suite.version,
            run_id=run_id,
            started_at=datetime.now(timezone.utc),
        )

        semaphore = asyncio.Semaphore(self.concurrency)

        async with ResponseCache() as cache:
            tasks = [
                self._run_case(case, cache, semaphore)
                for case in self.suite.cases
            ]
            results = await asyncio.gather(*tasks, return_exceptions=False)

        suite_result.results = list(results)
        suite_result.finished_at = datetime.now(timezone.utc)
        return suite_result

    async def _run_case(
        self,
        case: TestCase,
        cache: ResponseCache,
        semaphore: asyncio.Semaphore,
    ) -> TestResult:
        if case.skip:
            return TestResult(
                case_id=case.id,
                description=case.description,
                verdict=Verdict.SKIP,
                raw_output="",
                tags=case.tags,
            )

        async with semaphore:
            return await self._execute_case(case, cache)

    async def _execute_case(self, case: TestCase, cache: ResponseCache) -> TestResult:
        provider_cfg = self.suite.resolve_provider(case)
        provider = ProviderRegistry.get(provider_cfg.name)

        messages = [{"role": m.role, "content": m.content} for m in case.messages]
        system = case.system

        start = time.perf_counter()
        cached = False
        from_cache = None

        # ── Cache lookup ───────────────────────────────────────────────────────
        if self.use_cache:
            from_cache = await cache.get(
                provider=provider_cfg.name,
                model=provider_cfg.model,
                temperature=provider_cfg.temperature,
                messages=messages,
                system=system,
            )

        if from_cache is not None:
            response = from_cache
            cached = True
        else:
            # ── Provider call (with retries handled inside provider) ────────────
            try:
                response = await asyncio.wait_for(
                    provider.complete(messages=messages, config=provider_cfg, system=system),
                    timeout=case.timeout or get_settings().default_timeout,
                )
            except asyncio.TimeoutError:
                duration_ms = (time.perf_counter() - start) * 1000
                return TestResult(
                    case_id=case.id,
                    description=case.description,
                    verdict=Verdict.ERROR,
                    raw_output="",
                    failure_reason=f"Timed out after {case.timeout}s",
                    duration_ms=duration_ms,
                    provider_name=provider_cfg.name,
                    model_name=provider_cfg.model,
                    error="TimeoutError",
                    tags=case.tags,
                )
            except Exception as exc:
                duration_ms = (time.perf_counter() - start) * 1000
                return TestResult(
                    case_id=case.id,
                    description=case.description,
                    verdict=Verdict.ERROR,
                    raw_output="",
                    failure_reason=str(exc),
                    duration_ms=duration_ms,
                    provider_name=provider_cfg.name,
                    model_name=provider_cfg.model,
                    error=type(exc).__name__,
                    tags=case.tags,
                )

            if self.use_cache:
                await cache.set(
                    provider=provider_cfg.name,
                    model=provider_cfg.model,
                    temperature=provider_cfg.temperature,
                    messages=messages,
                    response=response,
                    system=system,
                )

        duration_ms = (time.perf_counter() - start) * 1000

        # ── Run evaluators ─────────────────────────────────────────────────────
        evaluator_results = await self._run_evaluators(
            output=response.text,
            evaluators=case.evaluators,
            provider_cfg=provider_cfg,
        )

        # Overall verdict: PASS only if all evaluators pass
        if all(r.verdict == Verdict.PASS for r in evaluator_results):
            verdict = Verdict.PASS
            failure_reason = ""
        elif any(r.verdict == Verdict.ERROR for r in evaluator_results):
            verdict = Verdict.ERROR
            failures = [r for r in evaluator_results if r.verdict == Verdict.ERROR]
            failure_reason = "; ".join(r.message for r in failures)
        else:
            verdict = Verdict.FAIL
            failures = [r for r in evaluator_results if r.verdict == Verdict.FAIL]
            failure_reason = "; ".join(r.message for r in failures)

        result = TestResult(
            case_id=case.id,
            description=case.description,
            verdict=verdict,
            raw_output=response.text,
            evaluator_results=evaluator_results,
            failure_reason=failure_reason,
            duration_ms=duration_ms,
            provider_name=provider_cfg.name,
            model_name=response.model or provider_cfg.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cached=cached,
            tags=case.tags,
        )

        if self.on_result:
            self.on_result(result)

        return result

    async def _run_evaluators(
        self,
        output: str,
        evaluators: list[EvaluatorConfig],
        provider_cfg: Any,
    ) -> list[EvaluatorResult]:
        tasks = [
            self._run_single_evaluator(output, ev_cfg, provider_cfg)
            for ev_cfg in evaluators
        ]
        return list(await asyncio.gather(*tasks))

    async def _run_single_evaluator(
        self,
        output: str,
        ev_cfg: EvaluatorConfig,
        provider_cfg: Any,
    ) -> EvaluatorResult:
        try:
            evaluator = EvaluatorRegistry.get(ev_cfg.type)
            return await evaluator.evaluate(
                output=output,
                config=ev_cfg,
                provider=provider_cfg,
            )
        except Exception as exc:
            return EvaluatorResult(
                evaluator_type=getattr(ev_cfg, "type", "unknown"),
                verdict=Verdict.ERROR,
                message=f"Evaluator raised: {exc}",
            )
