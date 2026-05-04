# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2024-01-01

### Added
- Initial release
- YAML-defined test suites with full Pydantic v2 validation
- Async concurrent test runner with configurable parallelism
- Pluggable evaluator system: exact, semantic, regex, JSON schema, LLM-as-judge
- Multi-provider support: OpenAI, Anthropic, Gemini, Ollama
- SQLite-backed response cache to avoid redundant API calls
- Git-aware baseline management with semantic versioning
- Semantic differ for human-readable regression output
- Rich terminal reporter with live progress and color-coded diffs
- HTML reporter with self-contained shareable reports
- JSON reporter for CI/CD pipeline integration
- JUnit XML reporter for test framework compatibility
- Typer CLI: `run`, `baseline`, `diff`, `doctor`, `init`
- Full type annotations throughout (mypy strict)
- 80%+ test coverage on unit + integration layers

[Unreleased]: https://github.com/yourusername/promptdiff/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yourusername/promptdiff/releases/tag/v0.1.0
