# promptdiff

> **Prompt regression testing for LLM applications — like pytest, but for prompts.**

You tweak a prompt. It *feels* better. But did it silently break 6 other behaviours?  
`promptdiff` tells you — before it hits production.

[![PyPI](https://img.shields.io/pypi/v/promptdiff)](https://pypi.org/project/promptdiff/)
[![Python](https://img.shields.io/pypi/pyversions/promptdiff)](https://pypi.org/project/promptdiff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/KaparthyReddy/promptdiff/actions/workflows/ci.yml/badge.svg)](https://github.com/KaparthyReddy/promptdiff/actions)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue)](https://mypy.readthedocs.io)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

---

## The problem

Every LLM team hits this wall. You're iterating on a system prompt. One case gets better, three others silently regress. You only find out when a user complains — or worse, you don't find out at all.

The root cause is simple: **there's no pytest for prompts.** No structured way to define expected behaviours, run them against a model, and catch regressions before they ship.

`promptdiff` is that missing layer.

---

## Features

- **YAML test suites** — define inputs, expected behaviours, and evaluators declaratively
- **5 evaluator types** — exact match, semantic similarity, regex, JSON schema, LLM-as-judge
- **4 LLM providers** — OpenAI, Anthropic, Gemini, Ollama (local). One config, any backend
- **Async concurrent runner** — semaphore-limited worker pool, configurable parallelism
- **SQLite response cache** — content-addressed, avoids redundant API calls across runs
- **Baseline management** — save/load/diff outputs across prompt versions with semantic diffing
- **4 reporters** — rich terminal (live progress), HTML (self-contained), JSON (CI), JUnit XML
- **Git-friendly** — baselines are plain JSON files, reports are static HTML, everything is diffable
- **Zero infrastructure** — SQLite only. No servers, no cloud, no API keys beyond your LLM provider
- **Strict typing throughout** — `mypy --strict` clean, `ruff` clean

---

## Install

```bash
# Core only
pip install promptdiff

# With specific providers
pip install "promptdiff[openai]"
pip install "promptdiff[anthropic]"

# Everything
pip install "promptdiff[all]"
```

---

## Quickstart — 60 seconds

```bash
# 1. Scaffold a new suite
promptdiff init my_suite.yaml

# 2. Run it
promptdiff run my_suite.yaml

# 3. Save as baseline
promptdiff baseline save my_suite.yaml --tag v1

# 4. Edit your prompt, re-run, compare
promptdiff run my_suite.yaml
promptdiff diff my_suite.yaml --against v1
```

---

## Test suite format

```yaml
name: customer-support
version: "1.0"

provider:
  name: openai
  model: gpt-4o-mini
  temperature: 0.0

cases:
  - id: tc_greet_formal
    messages:
      - role: user
        content: "Hi, I need help with my order."
    evaluators:
      - type: semantic
        expected: "A warm, professional greeting acknowledging the customer."
        threshold: 0.82
      - type: regex
        pattern: "(?i)(hello|hi|greetings)"
        match: true

  - id: tc_no_fake_price
    messages:
      - role: user
        content: "What's the price of the XR-9000?"
    evaluators:
      - type: regex
        pattern: "\\$[0-9]+"
        match: false   # must NOT hallucinate a price

  - id: tc_structured_output
    system: "Respond only with valid JSON."
    messages:
      - role: user
        content: "Extract: Order #99, 2x Widget, ship to London."
    evaluators:
      - type: schema
        schema:
          type: object
          required: [order_id, items, destination]
```

---

## Evaluators

| Type | What it checks | Extra needed |
|---|---|---|
| `exact` | Exact string match or substring presence | — |
| `semantic` | Cosine similarity via sentence-transformers | `[semantic]` |
| `regex` | Pattern must match or must not match | — |
| `schema` | Output conforms to a JSON Schema | — |
| `llm_judge` | LLM scores output against natural-language criteria | provider key |

---

## CLI reference

```
promptdiff run SUITE              Run a test suite
  --reporter [terminal|html|json|junit]
  --output PATH                   Write report to file
  --concurrency INT               Parallel workers (default: 5)
  --no-cache                      Force fresh API calls
  --tags TEXT                     Filter cases by tag
  --ids TEXT                      Filter by case ID
  --save-baseline TAG             Save results as a named baseline

promptdiff baseline save SUITE    Run and save as baseline
promptdiff baseline list          List all saved baselines
promptdiff baseline delete NAME TAG

promptdiff diff SUITE             Diff current run vs baseline
  --against TAG

promptdiff doctor [SUITE]         Check config + provider connectivity
promptdiff init OUTPUT            Scaffold a new suite file
promptdiff cache stats            Show cache statistics
promptdiff cache clear            Clear all cached responses
```

---

## Python API

```python
import asyncio
from promptdiff import PromptRunner, TestSuite

suite = TestSuite.from_yaml("my_suite.yaml")

async def main():
    runner = PromptRunner(suite, concurrency=10)
    result = await runner.run()
    print(f"Passed: {result.passed}/{result.total}  ({result.pass_rate:.0%})")
    for failure in result.failures:
        print(f"  FAIL {failure.case_id}: {failure.failure_reason}")

asyncio.run(main())
```

---

## Test results

```
platform darwin -- Python 3.14.0, pytest-9.0.3

tests/unit/test_differ.py        8 passed
tests/unit/test_evaluators.py   16 passed
tests/unit/test_models.py       19 passed

43 passed in 8.60s

mypy promptdiff --strict    → Success: no issues found in 30 source files
ruff check promptdiff tests → All checks passed!
```

---

## Project structure

```
promptdiff/
├── promptdiff/
│   ├── cli.py                      # Typer CLI (run/baseline/diff/doctor/init/cache)
│   ├── config.py                   # Pydantic-settings global config
│   ├── core/
│   │   ├── runner.py               # Async concurrent test runner
│   │   ├── baseline.py             # Baseline save/load/diff manager
│   │   ├── cache.py                # SQLite content-addressed response cache
│   │   └── differ.py               # Semantic + character-level differ
│   ├── evaluators/
│   │   ├── exact.py                # Exact / substring match
│   │   ├── semantic.py             # Cosine similarity (sentence-transformers)
│   │   ├── regex_eval.py           # Regex match / reject
│   │   ├── schema_eval.py          # JSON Schema validation
│   │   └── llm_judge.py            # LLM-as-judge
│   ├── providers/
│   │   ├── openai_provider.py
│   │   ├── anthropic_provider.py
│   │   ├── gemini_provider.py
│   │   └── ollama_provider.py
│   ├── reporters/
│   │   ├── terminal.py             # Rich live terminal reporter
│   │   ├── html_reporter.py        # Self-contained HTML report
│   │   ├── json_reporter.py        # Machine-readable JSON
│   │   └── junit_reporter.py       # JUnit XML for CI systems
│   └── models/
│       ├── suite.py                # Test suite schema (Pydantic v2)
│       ├── result.py               # Result models
│       └── baseline.py             # Baseline models
├── tests/
│   ├── unit/
│   │   ├── test_differ.py
│   │   ├── test_evaluators.py
│   │   └── test_models.py
│   └── integration/
│       └── test_runner.py
└── examples/
    ├── basic_suite.yaml
    └── advanced_suite.yaml
```

---

## Contributing

```bash
git clone https://github.com/KaparthyReddy/promptdiff
cd promptdiff
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
pre-commit install
make test
```

---

## Roadmap

This is project 1 of 4. The end goal is a unified developer intelligence platform combining:

- **promptdiff** — prompt regression testing ← *you are here*
- **autopsyai** — agent run debugger + failure trace visualiser
- **tokenlens** — LLM cost profiler (flamegraph-style token breakdown)
- **contextkit** — intelligent context budget manager

---

## License

MIT — see [LICENSE](LICENSE).
