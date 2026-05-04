"""
SemanticDiffer — produces human-readable diffs between LLM outputs.

Combines character-level unified diffs with optional semantic similarity
scores to give reviewers both a precise and an intuitive view of what changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
from typing import Any


@dataclass
class LineDiff:
    """A single line in a unified diff."""

    kind: str          # "equal" | "insert" | "delete" | "replace"
    old_line: str = ""
    new_line: str = ""


@dataclass
class OutputDiff:
    """Full diff result between two LLM outputs."""

    old_text: str
    new_text: str
    line_diffs: list[LineDiff] = field(default_factory=list)
    unified_patch: str = ""
    char_similarity: float = 0.0        # difflib sequence similarity 0-1
    semantic_similarity: float | None = None  # cosine similarity if available
    is_identical: bool = False

    @property
    def changed_line_count(self) -> int:
        return sum(1 for ln in self.line_diffs if ln.kind != "equal")

    @property
    def summary(self) -> str:
        if self.is_identical:
            return "Outputs are identical."
        parts = [f"~{self.char_similarity:.0%} character similarity"]
        if self.semantic_similarity is not None:
            parts.append(f"{self.semantic_similarity:.0%} semantic similarity")
        parts.append(f"{self.changed_line_count} line(s) changed")
        return " · ".join(parts)


# Module-level cache so the embedding model is only loaded once
_st_model_cache: dict[str, Any] = {}


class SemanticDiffer:
    """
    Generates structured diffs between two LLM output strings.

    Usage::

        differ = SemanticDiffer()
        diff = differ.diff(old_output, new_output)
        print(diff.summary)
        print(diff.unified_patch)
    """

    def __init__(self, context_lines: int = 3) -> None:
        self.context_lines = context_lines

    def diff(
        self,
        old_text: str,
        new_text: str,
        old_label: str = "baseline",
        new_label: str = "current",
    ) -> OutputDiff:
        """
        Compute a full diff between old_text and new_text.

        Args:
            old_text:  The baseline/reference output.
            new_text:  The current output to compare against.
            old_label: Label shown in the unified diff header for old_text.
            new_label: Label shown in the unified diff header for new_text.

        Returns:
            An OutputDiff with line diffs, patch, and similarity scores.
        """
        if old_text == new_text:
            return OutputDiff(
                old_text=old_text,
                new_text=new_text,
                char_similarity=1.0,
                semantic_similarity=1.0,
                is_identical=True,
            )

        old_lines = old_text.splitlines(keepends=True)
        new_lines = new_text.splitlines(keepends=True)

        # Unified patch
        patch_lines = list(difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=old_label,
            tofile=new_label,
            n=self.context_lines,
        ))
        unified_patch = "".join(patch_lines)

        # Structured line diff
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        diffs: list[LineDiff] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                diffs.extend(
                    LineDiff(kind="equal", old_line=ln, new_line=ln)
                    for ln in old_lines[i1:i2]
                )
            elif tag == "insert":
                diffs.extend(LineDiff(kind="insert", new_line=ln) for ln in new_lines[j1:j2])
            elif tag == "delete":
                diffs.extend(LineDiff(kind="delete", old_line=ln) for ln in old_lines[i1:i2])
            elif tag == "replace":
                old_chunk = old_lines[i1:i2]
                new_chunk = new_lines[j1:j2]
                diffs.extend(
                    LineDiff(kind="replace", old_line=o, new_line=n)
                    for o, n in zip(old_chunk, new_chunk, strict=False)
                )
                diffs.extend(
                    LineDiff(kind="delete", old_line=ln)
                    for ln in old_chunk[len(new_chunk):]
                )
                diffs.extend(
                    LineDiff(kind="insert", new_line=ln)
                    for ln in new_chunk[len(old_chunk):]
                )

        char_sim = difflib.SequenceMatcher(None, old_text, new_text).ratio()
        sem_sim = _try_semantic_similarity(old_text, new_text)

        return OutputDiff(
            old_text=old_text,
            new_text=new_text,
            line_diffs=diffs,
            unified_patch=unified_patch,
            char_similarity=char_sim,
            semantic_similarity=sem_sim,
            is_identical=False,
        )

    def bulk_diff(
        self,
        pairs: list[tuple[str, str]],
        labels: list[tuple[str, str]] | None = None,
    ) -> list[OutputDiff]:
        """Diff multiple (old, new) pairs at once."""
        if labels is None:
            labels = [("baseline", "current")] * len(pairs)
        return [
            self.diff(old, new, old_lbl, new_lbl)
            for (old, new), (old_lbl, new_lbl) in zip(pairs, labels, strict=False)
        ]


def _try_semantic_similarity(a: str, b: str) -> float | None:
    """Return cosine similarity using sentence-transformers, or None if unavailable."""
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        model_name = "all-MiniLM-L6-v2"
        if model_name not in _st_model_cache:
            _st_model_cache[model_name] = SentenceTransformer(model_name)
        model: Any = _st_model_cache[model_name]
        embs = model.encode([a, b], convert_to_numpy=True)
        a_n = embs[0] / (np.linalg.norm(embs[0]) + 1e-10)
        b_n = embs[1] / (np.linalg.norm(embs[1]) + 1e-10)
        return float(np.dot(a_n, b_n))
    except Exception:
        return None
