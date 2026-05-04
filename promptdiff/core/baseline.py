"""
Baseline manager — save, load, list, and diff test suite baselines.

Baselines are stored as JSON files in the configured baseline directory,
named by tag. The diff engine compares current results against a saved
baseline and classifies each case as regression, improvement, or changed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import TYPE_CHECKING, Any

from promptdiff.config import get_settings
from promptdiff.models.baseline import Baseline, BaselineDiff, BaselineEntry, DiffEntry
from promptdiff.models.result import SuiteResult, Verdict

if TYPE_CHECKING:
    from pathlib import Path

_log = __import__("logging").getLogger(__name__)


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    """Load JSON from path, returning None and logging on error."""
    try:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _log.debug("Skipping unreadable baseline file %s: %s", path, exc)
        return None
    else:
        return raw


class BaselineManager:
    """
    Persists and retrieves baselines for a named suite.

    Files are stored as:
        <baseline_dir>/<suite_name>/<tag>.json
    """

    def __init__(self, baseline_dir: Path | None = None) -> None:
        self._dir = (baseline_dir or get_settings().baseline_dir).expanduser().resolve()

    def _suite_dir(self, suite_name: str) -> Path:
        d = self._dir / _sanitize(suite_name)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _path(self, suite_name: str, tag: str) -> Path:
        return self._suite_dir(suite_name) / f"{_sanitize(tag)}.json"

    # ── Save ──────────────────────────────────────────────────────────────────

    def save(self, result: SuiteResult, tag: str, notes: str = "") -> Baseline:
        """
        Persist a SuiteResult as a named baseline.

        Args:
            result: The run result to snapshot.
            tag:    Version label, e.g. "v1", "before-refactor", or a timestamp.
            notes:  Optional human-readable annotation stored with the baseline.

        Returns:
            The persisted Baseline object.
        """
        entries: dict[str, BaselineEntry] = {}
        for r in result.results:
            best_score: float | None = None
            for ev in r.evaluator_results:
                if ev.score is not None:
                    best_score = max(best_score or 0.0, ev.score)
            entries[r.case_id] = BaselineEntry(
                case_id=r.case_id,
                raw_output=r.raw_output,
                verdict=r.verdict.value,
                score=best_score,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                model_name=r.model_name,
                provider_name=r.provider_name,
            )

        baseline = Baseline(
            tag=tag,
            suite_name=result.suite_name,
            suite_version=result.suite_version,
            created_at=datetime.now(timezone.utc),
            entries=entries,
            notes=notes,
        )

        path = self._path(result.suite_name, tag)
        path.write_text(
            json.dumps(baseline.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return baseline

    # ── Load ──────────────────────────────────────────────────────────────────

    def load(self, suite_name: str, tag: str) -> Baseline:
        """Load a baseline by suite name and tag."""
        path = self._path(suite_name, tag)
        if not path.exists():
            available = self.list_tags(suite_name)
            raise FileNotFoundError(
                f"Baseline '{tag}' not found for suite '{suite_name}'. Available: {available}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        return Baseline.model_validate(data)

    def load_latest(self, suite_name: str) -> Baseline:
        """Load the most recently created baseline for a suite."""
        tags = self.list_tags(suite_name)
        if not tags:
            raise FileNotFoundError(f"No baselines found for suite '{suite_name}'.")
        # Sort by file mtime descending
        suite_dir = self._suite_dir(suite_name)
        latest_tag = max(
            tags,
            key=lambda t: (suite_dir / f"{_sanitize(t)}.json").stat().st_mtime,
        )
        return self.load(suite_name, latest_tag)

    # ── List ──────────────────────────────────────────────────────────────────

    def list_tags(self, suite_name: str) -> list[str]:
        """Return all saved baseline tags for a suite, sorted by creation time."""
        suite_dir = self._suite_dir(suite_name)
        files = sorted(suite_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        return [p.stem for p in files]

    def list_all(self) -> dict[str, list[dict[str, Any]]]:
        """
        Return a summary of all baselines across all suites.

        Returns:
            {suite_name: [{tag, created_at, notes}, ...]}
        """
        result: dict[str, list[dict[str, Any]]] = {}
        if not self._dir.exists():
            return result
        for suite_dir in self._dir.iterdir():
            if not suite_dir.is_dir():
                continue
            entries = []
            for f in sorted(suite_dir.glob("*.json"), key=lambda p: p.stat().st_mtime):
                data = _safe_load_json(f)
                if data is not None:
                    entries.append(
                        {
                            "tag": data.get("tag", f.stem),
                            "created_at": data.get("created_at", ""),
                            "notes": data.get("notes", ""),
                            "cases": len(data.get("entries", {})),
                        }
                    )
            if entries:
                result[suite_dir.name] = entries
        return result

    # ── Delete ────────────────────────────────────────────────────────────────

    def delete(self, suite_name: str, tag: str) -> None:
        """Delete a baseline by tag."""
        path = self._path(suite_name, tag)
        if not path.exists():
            raise FileNotFoundError(f"Baseline '{tag}' not found for suite '{suite_name}'.")
        path.unlink()

    # ── Diff ──────────────────────────────────────────────────────────────────

    def diff(self, result: SuiteResult, baseline: Baseline) -> BaselineDiff:
        """
        Compare a SuiteResult against a saved baseline.

        Classifies each case as:
        - regression:  was PASS in baseline, now FAIL/ERROR
        - improvement: was FAIL/ERROR in baseline, now PASS
        - changed:     output text changed but verdict unchanged
        - (none):      identical verdict and output
        """
        current_map = {r.case_id: r for r in result.results}
        baseline_ids = baseline.case_ids()
        current_ids = set(current_map.keys())

        new_cases = sorted(current_ids - baseline_ids)
        removed_cases = sorted(baseline_ids - current_ids)

        diff_entries: list[DiffEntry] = []
        for case_id in sorted(current_ids & baseline_ids):
            current = current_map[case_id]
            base = baseline.get(case_id)
            assert base is not None

            base_pass = base.verdict == Verdict.PASS.value
            curr_pass = current.verdict == Verdict.PASS

            regression = base_pass and not curr_pass
            improvement = not base_pass and curr_pass
            output_changed = base.raw_output.strip() != current.raw_output.strip()
            changed = output_changed and not regression and not improvement

            # Optionally compute semantic similarity if available
            sim: float | None = None
            if output_changed:
                sim = _try_semantic_similarity(base.raw_output, current.raw_output)

            diff_entries.append(
                DiffEntry(
                    case_id=case_id,
                    baseline_output=base.raw_output,
                    current_output=current.raw_output,
                    baseline_verdict=base.verdict,
                    current_verdict=current.verdict.value,
                    semantic_similarity=sim,
                    regression=regression,
                    improvement=improvement,
                    changed=changed,
                )
            )

        return BaselineDiff(
            baseline_tag=baseline.tag,
            suite_name=result.suite_name,
            entries=diff_entries,
            new_cases=new_cases,
            removed_cases=removed_cases,
        )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _sanitize(name: str) -> str:
    """Make a string safe for use as a filename."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _try_semantic_similarity(a: str, b: str) -> float | None:
    """Attempt to compute cosine similarity; return None if deps unavailable."""
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode([a, b], convert_to_numpy=True)
        a_norm = embeddings[0] / (np.linalg.norm(embeddings[0]) + 1e-10)
        b_norm = embeddings[1] / (np.linalg.norm(embeddings[1]) + 1e-10)
        return float(np.dot(a_norm, b_norm))
    except Exception:
        return None
