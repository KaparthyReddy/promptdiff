# ruff: noqa: E501
"""Self-contained HTML reporter — produces a single shareable .html file."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from jinja2 import Environment, Template

if TYPE_CHECKING:
    from promptdiff.models.result import SuiteResult

_TEMPLATE_SRC = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>promptdiff — {{ result.suite_name }}</title>
<style>
  :root {
    --pass:  #22c55e; --fail: #ef4444; --err: #f59e0b;
    --skip:  #94a3b8; --bg: #0f172a;  --surface: #1e293b;
    --border:#334155;  --text:#e2e8f0; --muted:#94a3b8;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:'Inter',system-ui,sans-serif; background:var(--bg);
         color:var(--text); padding:2rem; font-size:14px; }
  h1   { font-size:1.5rem; font-weight:700; color:#38bdf8; margin-bottom:.25rem; }
  .meta { color:var(--muted); font-size:.85rem; margin-bottom:2rem; }
  /* ── stats ── */
  .stats { display:flex; gap:1rem; flex-wrap:wrap; margin-bottom:2rem; }
  .stat  { background:var(--surface); border:1px solid var(--border);
            border-radius:.5rem; padding:.75rem 1.25rem; min-width:110px; }
  .stat .val { font-size:1.5rem; font-weight:700; }
  .stat .lbl { font-size:.75rem; color:var(--muted); margin-top:.1rem; }
  .green { color:var(--pass); } .red { color:var(--fail); }
  .amber { color:var(--err);  } .sky  { color:#38bdf8; }
  /* ── table ── */
  table { width:100%; border-collapse:collapse; }
  thead th { background:var(--surface); padding:.6rem 1rem; text-align:left;
              border-bottom:2px solid var(--border); font-weight:600;
              color:var(--muted); font-size:.8rem; text-transform:uppercase; letter-spacing:.05em; }
  tbody tr { border-bottom:1px solid var(--border); }
  tbody tr:hover { background:var(--surface); }
  td   { padding:.6rem 1rem; vertical-align:top; }
  .badge { display:inline-flex; align-items:center; gap:.3rem; padding:.2rem .55rem;
            border-radius:9999px; font-size:.78rem; font-weight:600; }
  .badge-pass  { background:#14532d; color:var(--pass); }
  .badge-fail  { background:#7f1d1d; color:var(--fail); }
  .badge-error { background:#78350f; color:var(--err); }
  .badge-skip  { background:#1e293b; color:var(--skip); }
  .score  { font-variant-numeric:tabular-nums; }
  .detail { color:var(--muted); font-size:.82rem; max-width:420px;
            word-break:break-word; }
  pre   { background:#0f172a; border:1px solid var(--border); border-radius:.4rem;
          padding:.75rem; overflow-x:auto; white-space:pre-wrap; word-break:break-word;
          font-size:.8rem; color:#cbd5e1; margin-top:.4rem; }
  details summary { cursor:pointer; color:#38bdf8; font-size:.82rem;
                    list-style:none; user-select:none; }
  details summary::-webkit-details-marker { display:none; }
  footer { margin-top:3rem; color:var(--muted); font-size:.78rem; text-align:center; }
</style>
</head>
<body>

<h1>promptdiff</h1>
<p class="meta">
  Suite: <strong>{{ result.suite_name }}</strong> v{{ result.suite_version }}
  &nbsp;·&nbsp;
  Run ID: <code>{{ result.run_id }}</code>
  &nbsp;·&nbsp;
  {{ result.started_at.strftime("%Y-%m-%d %H:%M UTC") }}
</p>

<div class="stats">
  <div class="stat"><div class="val green">{{ result.passed }}</div><div class="lbl">Passed</div></div>
  <div class="stat"><div class="val red">{{ result.failed }}</div><div class="lbl">Failed</div></div>
  <div class="stat"><div class="val amber">{{ result.errored }}</div><div class="lbl">Errors</div></div>
  <div class="stat"><div class="val sky">{{ "%.1f"|format(result.pass_rate * 100) }}%</div><div class="lbl">Pass rate</div></div>
  <div class="stat"><div class="val sky">{{ "%.2f"|format(result.duration_ms / 1000) }}s</div><div class="lbl">Duration</div></div>
  <div class="stat"><div class="val sky">{{ result.total_tokens }}</div><div class="lbl">Tokens</div></div>
</div>

<table>
  <thead>
    <tr>
      <th>#</th><th>Case ID</th><th>Verdict</th><th>Score</th>
      <th>ms</th><th>Tokens</th><th>Detail / Output</th>
    </tr>
  </thead>
  <tbody>
  {% for r in result.results %}
  <tr>
    <td>{{ loop.index }}</td>
    <td><strong>{{ r.case_id }}</strong>
        {% if r.description %}<br/><span style="color:var(--muted);font-size:.8rem">{{ r.description|truncate(60) }}</span>{% endif %}
    </td>
    <td>
      {% if r.verdict.value == "pass" %}<span class="badge badge-pass">✓ PASS</span>
      {% elif r.verdict.value == "fail" %}<span class="badge badge-fail">✗ FAIL</span>
      {% elif r.verdict.value == "error" %}<span class="badge badge-error">⚠ ERROR</span>
      {% else %}<span class="badge badge-skip">⊘ SKIP</span>{% endif %}
    </td>
    <td class="score">{{ best_score(r) }}</td>
    <td>{{ "%.0f"|format(r.duration_ms) }}</td>
    <td>{{ r.total_tokens if r.total_tokens else "—" }}</td>
    <td>
      <div class="detail">
        {% if r.failure_reason %}<strong style="color:var(--fail)">{{ r.failure_reason|truncate(120) }}</strong>{% endif %}
        {% if r.raw_output %}
        <details>
          <summary>▸ View output ({{ r.raw_output|length }} chars{% if r.cached %}, cached{% endif %})</summary>
          <pre>{{ r.raw_output|e }}</pre>
        </details>
        {% endif %}
        {% if r.evaluator_results %}
        <details>
          <summary>▸ Evaluators ({{ r.evaluator_results|length }})</summary>
          {% for ev in r.evaluator_results %}
          <div style="margin-top:.4rem;font-size:.8rem">
            <span class="badge {% if ev.verdict.value == 'pass' %}badge-pass{% elif ev.verdict.value == 'fail' %}badge-fail{% else %}badge-error{% endif %}">
              {{ ev.evaluator_type }}
            </span>
            {% if ev.score is not none %} {{ "%.3f"|format(ev.score) }}{% endif %}
            — {{ ev.message|truncate(100) }}
          </div>
          {% endfor %}
        </details>
        {% endif %}
      </div>
    </td>
  </tr>
  {% endfor %}
  </tbody>
</table>

<footer>Generated by <strong>promptdiff</strong> · <a href="https://github.com/yourusername/promptdiff" style="color:#38bdf8">github.com/yourusername/promptdiff</a></footer>
</body>
</html>
"""


class HTMLReporter:
    """
    Renders a self-contained HTML report from a SuiteResult.

    The output is a single .html file with all styles inlined —
    no external dependencies, safe to share or commit to CI artifacts.
    """

    def __init__(self) -> None:
        self._env = Environment(autoescape=True)
        self._template: Template = self._env.from_string(_TEMPLATE_SRC)
        self._env.globals["best_score"] = _best_score_str

    def render(self, result: SuiteResult) -> str:
        """Return the full HTML string."""
        return self._template.render(result=result)

    def write(self, result: SuiteResult, path: Path) -> None:
        """Write the HTML report to a file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(result), encoding="utf-8")


def _best_score_str(r: object) -> str:
    scores = [ev.score for ev in r.evaluator_results if ev.score is not None]  # type: ignore[attr-defined]
    if not scores:
        return "—"
    return f"{min(scores):.3f}"
