"""
promptdiff CLI — entry point for all commands.

Commands:
    run       Run a test suite
    baseline  Save / list / delete baselines
    diff      Diff current suite results against a baseline
    doctor    Validate config and check provider connectivity
    init      Scaffold a new suite YAML file
    cache     Inspect or clear the response cache
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

from rich.console import Console
from rich.live import Live
import typer

from promptdiff import __version__

app = typer.Typer(
    name="promptdiff",
    help="Prompt regression testing for LLM apps — like pytest, but for prompts.",
    add_completion=True,
    rich_markup_mode="rich",
    no_args_is_help=True,
)

baseline_app = typer.Typer(help="Manage baselines (save / list / delete).", no_args_is_help=True)
cache_app = typer.Typer(help="Inspect or clear the response cache.", no_args_is_help=True)
app.add_typer(baseline_app, name="baseline")
app.add_typer(cache_app, name="cache")

console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"promptdiff {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option("--version", "-V", callback=_version_callback, is_eager=True),
    ] = None,
) -> None:
    pass


# ── run ───────────────────────────────────────────────────────────────────────


@app.command()
def run(
    suite_path: Annotated[Path, typer.Argument(help="Path to the YAML suite file.")],
    reporter: Annotated[
        str,
        typer.Option("--reporter", "-r", help="terminal|html|json|junit"),
    ] = "terminal",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write report to file."),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", help="Parallel workers."),
    ] = 5,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Disable response cache."),
    ] = False,
    tags: Annotated[
        str | None,
        typer.Option("--tags", help="Comma-separated tag filter."),
    ] = None,
    ids: Annotated[
        str | None,
        typer.Option("--ids", help="Comma-separated case ID filter."),
    ] = None,
    show_output: Annotated[
        bool,
        typer.Option("--show-output", help="Print LLM output in terminal report."),
    ] = False,
    save_baseline: Annotated[
        str | None,
        typer.Option("--save-baseline", help="Save results as baseline with this tag."),
    ] = None,
    fail_fast: Annotated[
        bool,
        typer.Option("--fail-fast", "-x", help="Stop on first failure."),
    ] = False,
) -> None:
    """Run a test suite and report results."""
    from promptdiff.core.baseline import BaselineManager
    from promptdiff.core.runner import PromptRunner
    from promptdiff.models.suite import TestSuite
    from promptdiff.reporters.html_reporter import HTMLReporter
    from promptdiff.reporters.json_reporter import JSONReporter
    from promptdiff.reporters.junit_reporter import JUnitReporter
    from promptdiff.reporters.terminal import TerminalReporter

    if not suite_path.exists():
        console.print(f"[red]Suite file not found:[/] {suite_path}")
        raise typer.Exit(1)

    try:
        suite = TestSuite.from_yaml(suite_path)
    except Exception as exc:
        console.print(f"[red]Failed to parse suite:[/] {exc}")
        raise typer.Exit(1) from exc

    if tags:
        suite = suite.filter_by_tags([t.strip() for t in tags.split(",")])
    if ids:
        suite = suite.filter_by_ids([i.strip() for i in ids.split(",")])

    if not suite.cases:
        console.print("[yellow]No cases matched the given filters.[/]")
        raise typer.Exit(0)

    console.print(
        f"[cyan]promptdiff[/] running [bold]{suite.name}[/] "
        f"— {len(suite.cases)} case(s), concurrency={concurrency}"
    )

    terminal_reporter = TerminalReporter()
    progress, task_id = terminal_reporter.make_progress(len(suite.cases))

    completed: list[object] = []

    def on_result(r: object) -> None:
        completed.append(r)
        progress.advance(task_id)

    runner = PromptRunner(
        suite,
        concurrency=concurrency,
        use_cache=not no_cache,
        on_result=on_result,
    )

    with Live(progress, console=console, refresh_per_second=10):
        result = asyncio.run(runner.run())

    # ── Emit report ────────────────────────────────────────────────────────────
    if reporter == "terminal" or (reporter != "terminal" and output is None):
        terminal_reporter.report(result, show_output=show_output)

    if reporter == "html":
        dest = output or Path(f"promptdiff_report_{result.run_id[:8]}.html")
        HTMLReporter().write(result, dest)
        console.print(f"[green]HTML report written to:[/] {dest}")

    elif reporter == "json":
        dest = output or Path(f"promptdiff_report_{result.run_id[:8]}.json")
        JSONReporter().write(result, dest)
        console.print(f"[green]JSON report written to:[/] {dest}")

    elif reporter == "junit":
        dest = output or Path("promptdiff_junit.xml")
        JUnitReporter().write(result, dest)
        console.print(f"[green]JUnit XML written to:[/] {dest}")

    # ── Save baseline ──────────────────────────────────────────────────────────
    if save_baseline:
        mgr = BaselineManager()
        mgr.save(result, tag=save_baseline)
        console.print(f"[green]Baseline saved:[/] {save_baseline}")

    raise typer.Exit(result.exit_code())


# ── baseline subcommands ───────────────────────────────────────────────────────


@baseline_app.command("save")
def baseline_save(
    suite_path: Annotated[Path, typer.Argument(help="Path to the YAML suite file.")],
    tag: Annotated[str, typer.Option("--tag", "-t", help="Baseline tag/version.")] = "",
    notes: Annotated[str, typer.Option("--notes", help="Human-readable annotation.")] = "",
    concurrency: Annotated[int, typer.Option("--concurrency", "-c")] = 5,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
) -> None:
    """Run the suite and save the results as a named baseline."""
    from datetime import datetime, timezone

    from promptdiff.core.baseline import BaselineManager
    from promptdiff.core.runner import PromptRunner
    from promptdiff.models.suite import TestSuite

    suite = TestSuite.from_yaml(suite_path)
    if not tag:
        tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    runner = PromptRunner(suite, concurrency=concurrency, use_cache=not no_cache)
    result = asyncio.run(runner.run())

    mgr = BaselineManager()
    baseline = mgr.save(result, tag=tag, notes=notes)
    n = len(baseline.entries)
    console.print(f"[green]✓ Baseline saved:[/] [bold]{baseline.tag}[/] ({n} cases)")


@baseline_app.command("list")
def baseline_list(
    suite_name: Annotated[str | None, typer.Argument(help="Suite name (optional).")] = None,
) -> None:
    """List all saved baselines."""
    from rich.table import Table

    from promptdiff.core.baseline import BaselineManager

    mgr = BaselineManager()
    all_baselines = mgr.list_all()

    if not all_baselines:
        console.print("[yellow]No baselines found.[/]")
        return

    table = Table(title="Saved Baselines", show_lines=True)
    table.add_column("Suite", style="cyan")
    table.add_column("Tag", style="bold")
    table.add_column("Cases", justify="right")
    table.add_column("Created", style="dim")
    table.add_column("Notes")

    for suite, entries in all_baselines.items():
        if suite_name and suite_name not in suite:
            continue
        for entry in entries:
            table.add_row(
                suite,
                entry["tag"],
                str(entry["cases"]),
                str(entry["created_at"])[:19],
                entry.get("notes", ""),
            )

    console.print(table)


@baseline_app.command("delete")
def baseline_delete(
    suite_name: Annotated[str, typer.Argument(help="Suite name.")],
    tag: Annotated[str, typer.Argument(help="Baseline tag to delete.")],
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
) -> None:
    """Delete a baseline."""
    from promptdiff.core.baseline import BaselineManager

    if not yes:
        typer.confirm(f"Delete baseline '{tag}' for suite '{suite_name}'?", abort=True)
    BaselineManager().delete(suite_name, tag)
    console.print(f"[green]Deleted baseline[/] [bold]{tag}[/].")


# ── diff ──────────────────────────────────────────────────────────────────────


@app.command()
def diff(
    suite_path: Annotated[Path, typer.Argument(help="Path to the YAML suite file.")],
    against: Annotated[str | None, typer.Option("--against", "-a", help="Baseline tag.")] = None,
    concurrency: Annotated[int, typer.Option("--concurrency", "-c")] = 5,
    no_cache: Annotated[bool, typer.Option("--no-cache")] = False,
) -> None:
    """Run the suite and diff results against a saved baseline."""
    from promptdiff.core.baseline import BaselineManager
    from promptdiff.core.runner import PromptRunner
    from promptdiff.models.suite import TestSuite
    from promptdiff.reporters.terminal import TerminalReporter

    suite = TestSuite.from_yaml(suite_path)
    mgr = BaselineManager()

    try:
        baseline = mgr.load(suite.name, against) if against else mgr.load_latest(suite.name)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    runner = PromptRunner(suite, concurrency=concurrency, use_cache=not no_cache)
    result = asyncio.run(runner.run())

    baseline_diff = mgr.diff(result, baseline)
    TerminalReporter().report_diff(baseline_diff)

    exit_code = 1 if baseline_diff.regressions else 0
    raise typer.Exit(exit_code)


# ── doctor ────────────────────────────────────────────────────────────────────


@app.command()
def doctor(
    suite_path: Annotated[Path | None, typer.Argument(help="Optional suite to validate.")] = None,
) -> None:
    """Validate configuration and check provider connectivity."""
    from promptdiff.config import get_settings
    from promptdiff.providers.base import ProviderRegistry

    ok = True
    console.print("[bold]promptdiff doctor[/]\n")

    # Settings
    settings = get_settings()
    console.print("[bold]Settings:[/]")
    console.print(f"  Cache DB:     {settings.cache_db}")
    console.print(f"  Baseline dir: {settings.baseline_dir}")
    console.print(f"  Concurrency:  {settings.concurrency}")

    # Provider keys
    console.print("\n[bold]Providers:[/]")
    checks = {
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
        "gemini": settings.google_api_key,
        "ollama": "local",
    }
    for name, key in checks.items():
        if key and key != "local":
            console.print(f"  [green]✓[/] {name} — key set ({key[:8]}…)")
        elif name == "ollama":
            reachable = asyncio.run(ProviderRegistry.get("ollama").health_check())
            if reachable:
                console.print("  [green]✓[/] ollama — reachable")
            else:
                console.print("  [dim]~[/] ollama — not running (OK if not using it)")
        else:
            console.print(f"  [dim]-[/] {name} — no key set")

    # Suite validation
    if suite_path:
        console.print("\n[bold]Suite validation:[/]")
        try:
            from promptdiff.models.suite import TestSuite

            suite = TestSuite.from_yaml(suite_path)
            console.print(f"  [green]✓[/] {suite.name} — {len(suite.cases)} cases, schema valid")
        except Exception as exc:
            console.print(f"  [red]✗[/] {exc}")
            ok = False

    console.print(
        f"\n[{'green' if ok else 'red'}]{'All checks passed.' if ok else 'Some checks failed.'}[/]"
    )
    raise typer.Exit(0 if ok else 1)


# ── init ──────────────────────────────────────────────────────────────────────


@app.command()
def init(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path to write the new suite YAML."),
    ] = Path("my_suite.yaml"),
    provider: Annotated[str, typer.Option("--provider")] = "openai",
    model: Annotated[str, typer.Option("--model")] = "gpt-4o-mini",
) -> None:
    """Scaffold a new suite YAML file with example cases."""
    template = f"""\
name: my-suite
version: "1.0"
description: "My promptdiff test suite"

provider:
  name: {provider}
  model: {model}
  temperature: 0.0
  max_tokens: 256

defaults:
  timeout: 30
  retry: 2

cases:
  - id: tc_example_exact
    description: Simple exact-match test
    messages:
      - role: user
        content: "What is 2 + 2?"
    evaluators:
      - type: exact
        expected: "4"
        contains: true

  - id: tc_example_semantic
    description: Semantic similarity test
    messages:
      - role: user
        content: "Explain what a Python list is in one sentence."
    evaluators:
      - type: semantic
        expected: "A Python list is an ordered, mutable collection of items."
        threshold: 0.75

  - id: tc_example_regex
    description: Output must not contain a URL
    messages:
      - role: user
        content: "Tell me a fun fact about the moon."
    evaluators:
      - type: regex
        pattern: "https?://"
        match: false
"""
    if output.exists():
        typer.confirm(f"{output} already exists. Overwrite?", abort=True)
    output.write_text(template, encoding="utf-8")
    console.print(f"[green]✓ Created[/] {output}")
    console.print(f"  Run with: [cyan]promptdiff run {output}[/]")


# ── cache subcommands ─────────────────────────────────────────────────────────


@cache_app.command("stats")
def cache_stats() -> None:
    """Show response cache statistics."""
    from promptdiff.core.cache import ResponseCache

    async def _stats() -> dict:  # type: ignore[type-arg]
        async with ResponseCache() as c:
            return await c.stats()

    stats = asyncio.run(_stats())
    console.print(f"Cached entries: [bold]{stats['entries']}[/]")
    console.print(f"Total chars:    [bold]{stats['total_chars']:,}[/]")


@cache_app.command("clear")
def cache_clear(yes: Annotated[bool, typer.Option("--yes", "-y")] = False) -> None:
    """Clear all cached responses."""
    from promptdiff.core.cache import ResponseCache

    if not yes:
        typer.confirm("Clear all cached responses?", abort=True)

    async def _clear() -> int:
        async with ResponseCache() as c:
            return await c.clear()

    deleted = asyncio.run(_clear())
    console.print(f"[green]Cleared {deleted} cached response(s).[/]")


if __name__ == "__main__":
    app()
