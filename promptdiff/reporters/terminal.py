"""Rich terminal reporter — live progress bar + colour-coded result table."""

from __future__ import annotations

from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from promptdiff.models.result import SuiteResult, TestResult, Verdict

if TYPE_CHECKING:
    from promptdiff.models.baseline import BaselineDiff

_VERDICT_STYLE: dict[Verdict, tuple[str, str]] = {
    Verdict.PASS: ("✓", "bold green"),
    Verdict.FAIL: ("✗", "bold red"),
    Verdict.ERROR: ("⚠", "bold yellow"),
    Verdict.SKIP: ("⊘", "dim"),
}

_PREVIEW_LEN = 300
_DESC_TRUNCATE = 80


class TerminalReporter:
    """
    Renders a live-updating terminal report using Rich.

    Supports two modes:
    - ``report(result)``     — print a finished SuiteResult
    - ``make_progress()``    — returns a Progress + task_id for live updates
    """

    def __init__(self, color: bool = True, output_path: Path | None = None) -> None:
        self.console = Console(
            highlight=False,
            force_terminal=color,
            file=output_path.open("w") if output_path else None,
        )

    # ── Post-run report ───────────────────────────────────────────────────────

    def report(self, result: SuiteResult, show_output: bool = False) -> None:
        """Print a fully rendered report for a completed SuiteResult."""
        self._print_header(result)
        self._print_results_table(result, show_output=show_output)
        self._print_summary(result)

    def _print_header(self, result: SuiteResult) -> None:
        title = f"[bold cyan]promptdiff[/] — [italic]{result.suite_name}[/] v{result.suite_version}"
        self.console.print(Panel(title, expand=False))

    def _print_results_table(self, result: SuiteResult, show_output: bool) -> None:
        table = Table(
            box=box.ROUNDED,
            show_header=True,
            header_style="bold magenta",
            show_lines=False,
            expand=True,
        )
        table.add_column("#", style="dim", width=4, no_wrap=True)
        table.add_column("ID", min_width=20, no_wrap=True)
        table.add_column("Verdict", width=8, justify="center")
        table.add_column("Score", width=7, justify="right")
        table.add_column("ms", width=7, justify="right")
        table.add_column("Tokens", width=8, justify="right")
        table.add_column("Detail", ratio=1)

        for i, r in enumerate(result.results, start=1):
            icon, style = _VERDICT_STYLE[r.verdict]
            verdict_text = Text(f"{icon} {r.verdict.value.upper()}", style=style)

            best_score = _best_score(r)
            score_str = f"{best_score:.2f}" if best_score is not None else "—"
            tokens_str = str(r.total_tokens) if r.total_tokens else "—"
            detail = (
                r.failure_reason
                if r.verdict != Verdict.PASS
                else (r.description[:_DESC_TRUNCATE] if r.description else "")
            )
            if r.cached:
                detail = f"[dim](cached)[/dim] {detail}"

            table.add_row(
                str(i),
                r.case_id,
                verdict_text,
                score_str,
                f"{r.duration_ms:.0f}",
                tokens_str,
                detail,
            )

            if show_output and r.raw_output:
                preview = r.raw_output[:_PREVIEW_LEN].replace("\n", " ")
                table.add_row("", "", "", "", "", "", f"[dim italic]{preview}…[/]")

        self.console.print(table)

    def _print_summary(self, result: SuiteResult) -> None:
        pass_pct = result.pass_rate * 100
        threshold_warn = 60
        color = "green" if pass_pct == 100 else ("yellow" if pass_pct >= threshold_warn else "red")  # noqa: PLR2004

        panels = [
            _stat_panel("Passed", f"[bold green]{result.passed}[/] / {result.total}", color),
            _stat_panel("Failed", f"[bold red]{result.failed}[/]", "red"),
            _stat_panel("Errors", f"[bold yellow]{result.errored}[/]", "yellow"),
            _stat_panel("Pass rate", f"[bold {color}]{pass_pct:.1f}%[/]", color),
            _stat_panel("Duration", f"{result.duration_ms / 1000:.2f}s", "cyan"),
            _stat_panel("Tokens", str(result.total_tokens), "cyan"),
        ]
        self.console.print(Columns(panels, expand=False, equal=True))

        if result.failures:
            self.console.print("\n[bold red]Failures:[/]")
            for f in result.failures:
                icon, _ = _VERDICT_STYLE[f.verdict]
                self.console.print(f"  {icon} [bold]{f.case_id}[/]: {f.failure_reason}")

    # ── Diff report ───────────────────────────────────────────────────────────

    def report_diff(self, diff: BaselineDiff) -> None:
        """Print a baseline diff report to the terminal."""
        self.console.rule(f"[bold]Diff vs baseline [cyan]{diff.baseline_tag}[/]")

        if not diff.regressions and not diff.improvements and not diff.changed:
            self.console.print("[bold green]✓ No changes detected.[/]")
            return

        if diff.regressions:
            self.console.print(f"\n[bold red]⬇ Regressions ({len(diff.regressions)})[/]")
            for e in diff.regressions:
                self.console.print(
                    f"  [red]✗[/] {e.case_id}: {e.baseline_verdict} → {e.current_verdict}"
                )

        if diff.improvements:
            self.console.print(f"\n[bold green]⬆ Improvements ({len(diff.improvements)})[/]")
            for e in diff.improvements:
                self.console.print(
                    f"  [green]✓[/] {e.case_id}: {e.baseline_verdict} → {e.current_verdict}"
                )

        if diff.changed:
            self.console.print(f"\n[bold yellow]~ Changed outputs ({len(diff.changed)})[/]")
            for e in diff.changed:
                sim = f" ({e.semantic_similarity:.0%} similar)" if e.semantic_similarity else ""
                self.console.print(f"  ~ {e.case_id}{sim}")

        if diff.new_cases:
            self.console.print(f"\n[cyan]+ New cases:[/] {', '.join(diff.new_cases)}")
        if diff.removed_cases:
            self.console.print(f"[dim]- Removed cases:[/] {', '.join(diff.removed_cases)}")

    # ── Live progress ─────────────────────────────────────────────────────────

    def make_progress(self, total: int) -> tuple[Progress, TaskID]:
        """Create a Rich Progress bar for live updates."""
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=self.console,
        )
        task_id = progress.add_task("[cyan]Running cases…", total=total)
        return progress, task_id


# ── Helpers ───────────────────────────────────────────────────────────────────


def _best_score(r: TestResult) -> float | None:
    scores = [ev.score for ev in r.evaluator_results if ev.score is not None]
    return min(scores) if scores else None


def _stat_panel(label: str, value: str, color: str) -> Panel:
    return Panel(
        f"[{color}]{value}[/]\n[dim]{label}[/]",
        expand=False,
        border_style=color,
        padding=(0, 2),
    )
