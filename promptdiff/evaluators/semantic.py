"""Semantic similarity evaluator using sentence-transformers embeddings."""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from promptdiff.evaluators.base import BaseEvaluator

if TYPE_CHECKING:
    from promptdiff.models.result import EvaluatorResult
    from promptdiff.models.suite import SemanticEvaluatorConfig


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> Any:
    """Load a SentenceTransformer model (cached per model name)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "The 'semantic' evaluator requires the sentence-transformers package.\n"
            "Install it with: pip install 'promptdiff[semantic]'"
        ) from e
    return SentenceTransformer(model_name)


def _cosine_similarity(a: Any, b: Any) -> float:
    """Compute cosine similarity between two 1-D numpy arrays."""
    import numpy as np

    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a_norm, b_norm))


class SemanticEvaluator(BaseEvaluator):
    """
    Passes when the cosine similarity between output and expected exceeds threshold.

    Uses sentence-transformers (MiniLM by default) to embed both strings and
    computes cosine similarity. Runs the CPU-bound embedding in a thread pool
    so it doesn't block the async event loop.

    Config options:
        expected:   Reference text to compare against.
        threshold:  Minimum cosine similarity to pass (0.0-1.0, default 0.80).
        model:      sentence-transformers model name (default 'all-MiniLM-L6-v2').
    """

    evaluator_type = "semantic"

    async def evaluate(  # type: ignore[override]
        self,
        output: str,
        config: SemanticEvaluatorConfig,
        **kwargs: Any,
    ) -> EvaluatorResult:
        loop = asyncio.get_running_loop()
        try:
            score = await loop.run_in_executor(
                None,
                self._compute_similarity,
                output,
                config.expected,
                config.model,
            )
        except ImportError as exc:
            return self._error(str(exc))

        passed = score >= config.threshold
        msg = (
            f"Similarity {score:.3f} {'≥' if passed else '<'} threshold {config.threshold:.2f}"
        )
        if passed:
            return self._pass(score=score, message=msg, threshold=config.threshold)
        return self._fail(score=score, message=msg, threshold=config.threshold)

    @staticmethod
    def _compute_similarity(output: str, expected: str, model_name: str) -> float:
        model = _load_model(model_name)
        embeddings = model.encode([output, expected], convert_to_numpy=True)
        return _cosine_similarity(embeddings[0], embeddings[1])
