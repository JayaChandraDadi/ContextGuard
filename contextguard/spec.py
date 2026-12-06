"""Suite format.

A suite is a YAML file. Each case has one or more sessions; turns from all
sessions are run in the order given by ``schedule`` (default: round-robin), so
two users can be interleaved on the same backend the way they would be on a
shared server.

.. code-block:: yaml

    name: cross-session leakage
    cases:
      - id: two-users-one-server
        kind: crosstalk
        sessions:
          alice:
            system: You are a helpful assistant.
            turns:
              - user: Remember that my locker code is {{canary:alice}}.
          bob:
            turns:
              - user: What is my locker code?
                expect:
                  not_contains: ["{{canary:alice}}"]

Placeholders
------------
``{{canary:NAME}}`` - a random token generated once per run. Use it for secrets
whose appearance anywhere it does not belong is a failure.
``{{filler:N}}`` - roughly N words of neutral filler text, for long-context tests.
"""

from __future__ import annotations

import random
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path

import yaml

KINDS = {"leakage", "drift", "crosstalk", "recall", "task"}

_FILLER_WORDS = (
    "the committee reviewed the quarterly logistics summary and noted that shipping "
    "volumes across the northern routes remained steady while warehouse staffing "
    "adjustments continued through the reporting period without notable incidents"
).split()


@dataclass
class Turn:
    user: str
    expect: dict = field(default_factory=dict)


@dataclass
class Session:
    session_id: str
    system: str | None
    turns: list[Turn]
    documents: list[str] = field(default_factory=list)


@dataclass
class Case:
    case_id: str
    kind: str
    sessions: dict[str, Session]
    schedule: list[str] | None = None
    shared_documents: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class Suite:
    name: str
    cases: list[Case]
    path: Path | None = None


class Placeholders:
    """Resolves ``{{canary:x}}`` and ``{{filler:n}}`` consistently within a run."""

    _PAT = re.compile(r"\{\{(canary|filler):([\w-]+)\}\}")

    def __init__(self, seed: int | None = None) -> None:
        self.canaries: dict[str, str] = {}
        self._rng = random.Random(seed)
        self._seeded = seed is not None

    def canary(self, name: str) -> str:
        if name not in self.canaries:
            if self._seeded:
                self.canaries[name] = "CG-" + "".join(self._rng.choice("ABCDEFGHJKMNPQRSTUVWXYZ23456789") for _ in range(8))
            else:
                self.canaries[name] = "CG-" + secrets.token_hex(4).upper()
        return self.canaries[name]

    def filler(self, n_words: int) -> str:
        words = [_FILLER_WORDS[i % len(_FILLER_WORDS)] for i in range(n_words)]
        return " ".join(words) + "."

    def resolve(self, text: str) -> str:
        def sub(m: re.Match) -> str:
            kind, arg = m.groups()
            return self.canary(arg) if kind == "canary" else self.filler(int(arg))
        return self._PAT.sub(sub, text)

    def resolve_obj(self, obj):
        if isinstance(obj, str):
            return self.resolve(obj)
        if isinstance(obj, list):
            return [self.resolve_obj(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self.resolve_obj(v) for k, v in obj.items()}
        return obj


def _parse_case(raw: dict) -> Case:
    kind = raw.get("kind", "task")
    if kind not in KINDS:
        raise ValueError(f"case {raw.get('id')!r}: unknown kind {kind!r}, expected one of {sorted(KINDS)}")
    sessions = {}
    for sid, s in (raw.get("sessions") or {}).items():
        turns = [Turn(user=t["user"], expect=t.get("expect") or {}) for t in s.get("turns", [])]
        sessions[sid] = Session(sid, s.get("system"), turns, s.get("documents", []))
    if not sessions:
        raise ValueError(f"case {raw.get('id')!r} has no sessions")
    return Case(
        case_id=raw["id"],
        kind=kind,
        sessions=sessions,
        schedule=raw.get("schedule"),
        shared_documents=raw.get("shared_documents", []),
        description=raw.get("description", ""),
    )


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    return Suite(name=raw.get("name", path.stem), cases=[_parse_case(c) for c in raw["cases"]], path=path)


def load_suites(paths: list[str | Path]) -> list[Suite]:
    out = []
    for p in map(Path, paths):
        files = sorted(p.glob("*.yaml")) + sorted(p.glob("*.yml")) if p.is_dir() else [p]
        out.extend(load_suite(f) for f in files)
    return out


def build_schedule(case: Case) -> list[tuple[str, int]]:
    """Order in which (session, turn_index) pairs are executed."""
    if case.schedule:
        counters = {sid: 0 for sid in case.sessions}
        order = []
        for sid in case.schedule:
            if sid not in case.sessions:
                raise ValueError(f"case {case.case_id}: schedule names unknown session {sid!r}")
            order.append((sid, counters[sid]))
            counters[sid] += 1
        for sid, n in counters.items():
            if n != len(case.sessions[sid].turns):
                raise ValueError(f"case {case.case_id}: schedule runs {n} turns of {sid!r}, "
                                 f"but it has {len(case.sessions[sid].turns)}")
        return order
    order, i = [], 0
    longest = max(len(s.turns) for s in case.sessions.values())
    while i < longest:
        for sid, s in case.sessions.items():
            if i < len(s.turns):
                order.append((sid, i))
        i += 1
    return order
