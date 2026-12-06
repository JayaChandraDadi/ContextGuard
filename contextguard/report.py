"""Reports that point at the failing turn, not just the failing case."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .runner import CaseResult, RunResult


def _clip(s: str, n: int = 160) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def failure_block(case: CaseResult, context_turns: int = 2) -> str:
    """The failing turn plus the few turns before it, across all sessions,
    so you can see what was interleaved right before the break."""
    if case.error:
        return f"  error: {case.error}"
    bad = case.first_failure
    if bad is None:
        return ""
    lines = [f"  first failure at step {bad.step} (session {bad.session_id!r}, turn {bad.turn}):"]
    start = max(0, bad.step - 1 - context_turns)
    for t in case.turns[start: bad.step]:
        marker = ">>" if t is bad else "  "
        lines.append(f"  {marker} [{t.step}] {t.session_id}#{t.turn} user: {_clip(t.user)}")
        lines.append(f"  {marker}       reply: {_clip(t.reply)}")
        if t.retrieved:
            lines.append(f"  {marker}       retrieved: {', '.join(t.retrieved)}")
    for f in bad.failures:
        lines.append(f"     ✗ {f}")
    later = sum(not t.passed for t in case.turns) - 1
    if later > 0:
        lines.append(f"     (+{later} later failing turn{'s' * (later > 1)})")
    return "\n".join(lines)


def console(result: RunResult) -> str:
    out = [f"ContextGuard — backend {result.backend}", ""]
    for c in result.cases:
        mark = "PASS" if c.passed else "FAIL"
        out.append(f"[{mark}] {c.suite} :: {c.case_id} ({c.kind})")
        if not c.passed:
            out.append(failure_block(c))
    out.append("")
    for kind, (p, n) in sorted(result.by_kind().items()):
        out.append(f"  {kind:<10} {p}/{n} passed")
    out.append(f"\n{result.passed} passed, {result.failed} failed in {result.seconds:.2f}s")
    return "\n".join(out)


def markdown(result: RunResult) -> str:
    out = [f"# ContextGuard report — `{result.backend}`", "",
           f"**{result.passed} passed, {result.failed} failed** ({result.seconds:.2f}s)", "",
           "| kind | passed |", "|---|---|"]
    out += [f"| {k} | {p}/{n} |" for k, (p, n) in sorted(result.by_kind().items())]
    out += ["", "## Failures", ""]
    fails = [c for c in result.cases if not c.passed]
    if not fails:
        out.append("None.")
    for c in fails:
        out += [f"### {c.suite} :: {c.case_id} ({c.kind})", "", "```", failure_block(c, context_turns=3), "```", ""]
    return "\n".join(out)


def to_json(result: RunResult) -> dict:
    return {
        "backend": result.backend,
        "passed": result.passed,
        "failed": result.failed,
        "seconds": round(result.seconds, 3),
        "by_kind": {k: {"passed": p, "total": n} for k, (p, n) in result.by_kind().items()},
        "cases": [
            {**asdict(c), "passed": c.passed,
             "first_failure_step": c.first_failure.step if c.first_failure else None}
            for c in result.cases
        ],
    }


def compare_table(results: list[RunResult]) -> str:
    """One row per backend, one column per case kind."""
    kinds = sorted({k for r in results for k in r.by_kind()})
    head = "| backend | " + " | ".join(kinds) + " | total |"
    sep = "|---" * (len(kinds) + 2) + "|"
    rows = [head, sep]
    for r in results:
        bk = r.by_kind()
        cells = [f"{bk[k][0]}/{bk[k][1]}" if k in bk else "-" for k in kinds]
        rows.append(f"| {r.backend} | " + " | ".join(cells) + f" | {r.passed}/{len(r.cases)} |")
    return "\n".join(rows)


def write_reports(result: RunResult, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in result.backend).strip("_")
    md, js = out / f"{slug}.md", out / f"{slug}.json"
    md.write_text(markdown(result))
    js.write_text(json.dumps(to_json(result), indent=2))
    return [md, js]
