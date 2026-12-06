"""pytest integration: every ``*.cg.yaml`` file becomes a test module and every
case in it becomes a test item.

    pytest suites/ --cg-url http://127.0.0.1:8080          # real model
    pytest suites/ --cg-demo global                        # offline demo backend

A failing item prints the same failing-turn block as the CLI.
"""

from __future__ import annotations

import pytest

from .backends import LlamaCppBackend, RagBackend
from .cli import _demo_backend
from .report import failure_block
from .retrieval import Retriever
from .runner import run_case
from .spec import Placeholders, load_suite


def pytest_addoption(parser):
    g = parser.getgroup("contextguard")
    g.addoption("--cg-url", default=None, help="llama-server URL to test")
    g.addoption("--cg-model", default="local")
    g.addoption("--cg-demo", default=None, help="offline demo backend bugs (none|global,forget,sticky,echo)")
    g.addoption("--cg-rag", choices=["scoped", "global"], default=None)
    g.addoption("--cg-seed", type=int, default=None)


def _backend(config):
    if config.getoption("--cg-demo") is not None:
        b = _demo_backend(config.getoption("--cg-demo"))
    elif config.getoption("--cg-url"):
        b = LlamaCppBackend(config.getoption("--cg-url"), config.getoption("--cg-model"))
    else:
        return None
    rag = config.getoption("--cg-rag")
    return RagBackend(b, Retriever(), scoped=rag == "scoped") if rag else b


def pytest_collect_file(parent, file_path):
    if file_path.name.endswith((".cg.yaml", ".cg.yml")):
        return SuiteFile.from_parent(parent, path=file_path)
    return None


class SuiteFile(pytest.File):
    def collect(self):
        suite = load_suite(self.path)
        for case in suite.cases:
            yield CaseItem.from_parent(self, name=case.case_id, suite=suite, case=case)


class CaseFailed(Exception):
    pass


class CaseItem(pytest.Item):
    def __init__(self, *, suite, case, **kw):
        super().__init__(**kw)
        self.suite, self.case = suite, case
        self.add_marker(getattr(pytest.mark, case.kind))

    def runtest(self):
        backend = _backend(self.config)
        if backend is None:
            pytest.skip("no backend: pass --cg-url or --cg-demo")
        res = run_case(self.case, backend, self.suite.name, Placeholders(self.config.getoption("--cg-seed")))
        if not res.passed:
            raise CaseFailed(failure_block(res))

    def repr_failure(self, excinfo):
        if isinstance(excinfo.value, CaseFailed):
            return f"{self.suite.name} :: {self.case.case_id}\n{excinfo.value}"
        return super().repr_failure(excinfo)

    def reportinfo(self):
        return self.path, 0, f"contextguard: {self.case.case_id}"
