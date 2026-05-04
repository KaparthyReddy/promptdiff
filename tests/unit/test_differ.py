"""Unit tests for SemanticDiffer."""

from __future__ import annotations

import pytest

from promptdiff.core.differ import SemanticDiffer


class TestSemanticDiffer:
    @pytest.fixture(autouse=True)
    def differ(self) -> SemanticDiffer:
        return SemanticDiffer(context_lines=2)

    def test_identical_texts(self, differ: SemanticDiffer) -> None:
        d = differ.diff("hello world", "hello world")
        assert d.is_identical
        assert d.char_similarity == 1.0
        assert d.changed_line_count == 0

    def test_completely_different(self, differ: SemanticDiffer) -> None:
        d = differ.diff("aaa", "bbb")
        assert not d.is_identical
        assert d.char_similarity < 1.0

    def test_unified_patch_non_empty_on_change(self, differ: SemanticDiffer) -> None:
        d = differ.diff("line one\nline two\n", "line one\nline THREE\n")
        assert "---" in d.unified_patch
        assert "+++" in d.unified_patch

    def test_line_diffs_contain_replace(self, differ: SemanticDiffer) -> None:
        d = differ.diff("line A\nline B\n", "line A\nline C\n")
        kinds = [ln.kind for ln in d.line_diffs if ln.kind != "equal"]
        assert "replace" in kinds or "insert" in kinds or "delete" in kinds

    def test_summary_identical(self, differ: SemanticDiffer) -> None:
        d = differ.diff("same", "same")
        assert "identical" in d.summary.lower()

    def test_summary_changed(self, differ: SemanticDiffer) -> None:
        d = differ.diff("old text", "new text")
        assert "similarity" in d.summary.lower()

    def test_bulk_diff(self, differ: SemanticDiffer) -> None:
        pairs = [("a", "b"), ("x", "x"), ("hello", "world")]
        diffs = differ.bulk_diff(pairs)
        assert len(diffs) == 3
        assert diffs[1].is_identical

    def test_char_similarity_range(self, differ: SemanticDiffer) -> None:
        d = differ.diff("The quick brown fox", "The quick brown dog")
        assert 0.0 <= d.char_similarity <= 1.0
