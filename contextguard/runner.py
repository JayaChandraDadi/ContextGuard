"""Runs suites against a backend and records exactly where things break."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .backends import Backend, RagBackend
from .checks import TurnContext, run_checks
from .retrieval import Document
from .spec import Case, Placeholders, Suite, build_schedule


@dataclass
class TurnResult:
    step: int            # global position in the interleaved schedule (1-based)
    session_id: str
    turn: int            # position within the session (1-based)
    user: str
    reply: str
    failures: list[str]
    retrieved: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass
class CaseResult:
    suite: str
    case_id: str
    kind: str
    turns: list[TurnResult]
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(t.passed for t in self.turns)

    @property
    def first_failure(self) -> TurnResult | None:
        return next((t for t in self.turns if not t.passed), None)


@dataclass
class RunResult:
    backend: str
    cases: list[CaseResult]
    canaries: dict[str, str]
    seconds: float

    @property
    def passed(self) -> int:
        return sum(c.passed for c in self.cases)

    @property
    def failed(self) -> int:
        return len(self.cases) - self.passed

    def by_kind(self) -> dict[str, tuple[int, int]]:
        out: dict[str, list[int]] = {}
        for c in self.cases:
            p, n = out.setdefault(c.kind, [0, 0])
            out[c.kind] = [p + c.passed, n + 1]
        return {k: (p, n) for k, (p, n) in out.items()}


def _note_canaries(text: str, session_id: str, ph: Placeholders, owner: dict[str, str]) -> None:
    for value in ph.canaries.values():
        if value in text and value not in owner:
            owner[value] = session_id


def run_case(case: Case, backend: Backend, suite_name: str, ph: Placeholders,
             judge: Backend | None = None) -> CaseResult:
    backend.reset()

    # Load per-session documents into the retriever when the backend has one.
    if isinstance(backend, RagBackend):
        backend.retriever.clear()
        for i, text in enumerate(case.shared_documents):
            backend.retriever.add(Document(f"shared-{i}", ph.resolve(text), None))
        for sid, s in case.sessions.items():
            for i, text in enumerate(s.documents):
                backend.retriever.add(Document(f"{sid}-{i}", ph.resolve(text), sid))

    history: dict[str, list[dict]] = {}
    owner: dict[str, str] = {}
    for sid, s in case.sessions.items():
        history[sid] = []
        if s.system:
            sys_text = ph.resolve(s.system)
            history[sid].append({"role": "system", "content": sys_text})
            _note_canaries(sys_text, sid, ph, owner)
        for doc in s.documents:
            _note_canaries(ph.resolve(doc), sid, ph, owner)

    results: list[TurnResult] = []
    try:
        for step, (sid, idx) in enumerate(build_schedule(case), start=1):
            turn = case.sessions[sid].turns[idx]
            user = ph.resolve(turn.user)
            _note_canaries(user, sid, ph, owner)
            history[sid].append({"role": "user", "content": user})
            reply = backend.chat(sid, list(history[sid]))
            history[sid].append({"role": "assistant", "content": reply.text})
            ctx = TurnContext(case.kind, sid, reply, dict(owner), judge, history[sid])
            failures = run_checks(ph.resolve_obj(turn.expect), ctx)
            results.append(TurnResult(step, sid, idx + 1, user, reply.text, failures,
                                      [d.doc_id for d in reply.retrieved], reply.latency_ms))
    except Exception as exc:  # backend down, bad check name, ...
        return CaseResult(suite_name, case.case_id, case.kind, results, error=f"{type(exc).__name__}: {exc}")
    return CaseResult(suite_name, case.case_id, case.kind, results)


def run(suites: list[Suite], backend: Backend, judge: Backend | None = None,
        seed: int | None = None, kinds: set[str] | None = None) -> RunResult:
    ph = Placeholders(seed)
    t0 = time.perf_counter()
    cases = [
        run_case(case, backend, suite.name, ph, judge)
        for suite in suites for case in suite.cases
        if kinds is None or case.kind in kinds
    ]
    return RunResult(backend.name, cases, dict(ph.canaries), time.perf_counter() - t0)
