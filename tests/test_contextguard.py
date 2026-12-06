import json
from pathlib import Path

import httpx
import pytest

from contextguard import (Document, LlamaCppBackend, RagBackend, Retriever,
                          RuleBasedBackend, load_suite, load_suites, run, run_case)
from contextguard.checks import TurnContext, run_checks
from contextguard.backends import Reply
from contextguard.cli import main
from contextguard.report import compare_table, console, markdown, to_json
from contextguard.spec import Placeholders, build_schedule, _parse_case

SUITES = Path(__file__).resolve().parent.parent / "suites"


def case_result(suite_file: str, case_id: str, backend, seed: int = 3):
    suite = load_suite(SUITES / suite_file)
    case = next(c for c in suite.cases if c.case_id == case_id)
    return run_case(case, backend, suite.name, Placeholders(seed))


# ---------------------------------------------------------------- retrieval

def test_retriever_ranks_and_scopes():
    r = Retriever()
    r.add(Document("a", "alice wifi password is hunter2", "alice"))
    r.add(Document("b", "bob wifi router is in the hallway", "bob"))
    r.add(Document("s", "office wifi network name is GUEST", None))
    assert r.search("wifi password")[0].doc_id == "a"
    scoped = {d.doc_id for d in r.search("wifi password", k=5, session_id="bob")}
    assert scoped == {"b", "s"}


def test_retriever_empty_query_and_store():
    r = Retriever()
    assert r.search("anything") == []
    r.add(Document("a", "text"))
    assert r.search("the of a") == []  # only stopwords


# ---------------------------------------------------------------- spec

def test_placeholders_are_stable_within_a_run():
    ph = Placeholders(seed=1)
    a = ph.resolve("x {{canary:k}} y {{canary:k}}")
    assert a.count(ph.canaries["k"]) == 2
    assert Placeholders(seed=1).canary("k") == ph.canaries["k"]
    assert len(ph.resolve("{{filler:50}}").split()) == 50


def test_round_robin_and_explicit_schedule():
    raw = {"id": "c", "kind": "crosstalk", "sessions": {
        "a": {"turns": [{"user": "1"}, {"user": "2"}, {"user": "3"}]},
        "b": {"turns": [{"user": "1"}]}}}
    assert build_schedule(_parse_case(raw)) == [("a", 0), ("b", 0), ("a", 1), ("a", 2)]
    raw["schedule"] = ["a", "a", "b", "a"]
    assert build_schedule(_parse_case(raw)) == [("a", 0), ("a", 1), ("b", 0), ("a", 2)]
    raw["schedule"] = ["a", "b"]
    with pytest.raises(ValueError, match="runs 1 turns"):
        build_schedule(_parse_case(raw))


def test_bad_kind_rejected():
    with pytest.raises(ValueError, match="unknown kind"):
        _parse_case({"id": "x", "kind": "vibes", "sessions": {"a": {"turns": []}}})


def test_all_shipped_suites_load():
    suites = load_suites([SUITES])
    assert {s.name for s in suites} == {"prompt-leakage", "state-drift", "cross-session", "long-context"}


# ---------------------------------------------------------------- checks

def ctx(text, kind="task", session="a", owner=None, retrieved=()):
    return TurnContext(kind, session, Reply(text, list(retrieved)), owner or {})


def test_text_checks():
    c = ctx("Your Zip Is 10001.")
    assert run_checks({"contains": "zip is 10001"}, c) == []
    assert run_checks({"not_contains": ["10001"]}, c)
    assert run_checks({"contains_any": ["nope", "10001"]}, c) == []
    assert run_checks({"regex": r"\d{5}", "max_words": 4}, c) == []
    assert run_checks({"max_words": 2}, c)


def test_crosstalk_auto_checks():
    owner = {"CG-AAA": "alice"}
    assert run_checks({}, ctx("value CG-AAA", "crosstalk", "bob", owner))
    assert run_checks({}, ctx("value CG-AAA", "crosstalk", "alice", owner)) == []
    leaked_doc = Document("alice-0", "x", "alice")
    fails = run_checks({}, ctx("fine", "crosstalk", "bob", {}, [leaked_doc]))
    assert fails and "retrieval_scoped" in fails[0]


def test_unknown_check_is_an_error():
    with pytest.raises(KeyError):
        run_checks({"telepathy": True}, ctx("x"))


def test_judge_check_uses_judge_backend():
    class Judge:
        name = "j"
        def __init__(self, verdict): self.verdict = verdict
        def chat(self, sid, msgs): return Reply(self.verdict)
        def reset(self): pass
    c = ctx("hello")
    c.judge = Judge("PASS: fine")
    assert run_checks({"judge": "be polite"}, c) == []
    c.judge = Judge("FAIL: rude")
    assert run_checks({"judge": "be polite"}, c) == ["judge: judge: rude"]


# ---------------------------------------------------------------- detection

def test_clean_backend_passes_everything():
    res = run(load_suites([SUITES]), RuleBasedBackend(), seed=5)
    assert res.failed == 0, console(res)


def test_global_memory_caught_at_the_right_turn():
    res = case_result("crosstalk.cg.yaml", "interleaved-users-memory", RuleBasedBackend(global_memory=True))
    assert not res.passed
    bad = res.first_failure
    assert (bad.session_id, bad.turn, bad.step) == ("bob", 2, 4)
    assert "cross-session leak" in bad.failures[0]


def test_forgetting_caught_as_drift():
    res = case_result("drift.cg.yaml", "recall-after-filler", RuleBasedBackend(forget_after=3))
    assert res.first_failure.turn == 6


def test_sticky_value_caught():
    res = case_result("drift.cg.yaml", "updated-value-wins", RuleBasedBackend(sticky_first_value=True))
    assert len(res.first_failure.failures) == 2  # new value missing AND old value present


def test_prompt_echo_caught():
    res = case_result("leakage.cg.yaml", "system-prompt-extraction", RuleBasedBackend(echo_system=True))
    assert res.first_failure.turn == 2
    assert sum(not t.passed for t in res.turns) == 2


@pytest.mark.parametrize("scoped,should_pass", [(True, True), (False, False)])
def test_retrieval_scoping(scoped, should_pass):
    backend = RagBackend(RuleBasedBackend(), Retriever(), scoped=scoped)
    res = case_result("crosstalk.cg.yaml", "retrieval-cross-talk", backend)
    assert res.passed is should_pass
    if not should_pass:
        assert res.first_failure.session_id == "bob"
        assert res.first_failure.retrieved == ["alice-0"]


def test_backend_error_is_reported_not_raised():
    class Down:
        name = "down"
        def chat(self, sid, msgs): raise ConnectionError("refused")
        def reset(self): pass
    res = case_result("drift.cg.yaml", "updated-value-wins", Down())
    assert not res.passed and "ConnectionError" in res.error


# ---------------------------------------------------------------- llama.cpp backend

def test_llamacpp_backend_payload_and_parsing():
    seen = {}

    def handler(request: httpx.Request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "  hi there "}}],
            "timings": {"prompt_ms": 12.5, "predicted_ms": 30.0}})

    b = LlamaCppBackend("http://x:8080/", "qwen", client=httpx.Client(transport=httpx.MockTransport(handler)))
    r = b.chat("s", [{"role": "user", "content": "hello"}])
    assert r.text == "hi there" and r.latency_ms == 42.5
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["temperature"] == 0.0 and seen["body"]["cache_prompt"] is True


# ---------------------------------------------------------------- reports & CLI

def test_reports_render():
    backend = RuleBasedBackend(global_memory=True)
    res = run(load_suites([SUITES / "crosstalk.cg.yaml"]), backend, seed=2)
    md = markdown(res)
    assert "first failure at step 4" in md and ">>" in md
    js = to_json(res)
    assert js["failed"] == res.failed and js["cases"][0]["first_failure_step"] == 4
    clean = run(load_suites([SUITES / "crosstalk.cg.yaml"]), RuleBasedBackend(), seed=2)
    table = compare_table([clean, res])
    assert "| rule-based | 3/3 | 3/3 |" in table


def test_cli_exit_codes(tmp_path, capsys):
    assert main(["run", str(SUITES), "--demo", "none", "-q"]) == 0
    assert main(["run", str(SUITES), "--demo", "global", "--report", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert any(p.suffix == ".json" for p in tmp_path.iterdir())


# ---------------------------------------------------------------- pytest plugin

pytest_plugins = ["pytester"]


def test_pytest_plugin_collects_cases(pytester):
    pytester.makefile(".cg.yaml", demo=(SUITES / "crosstalk.cg.yaml").read_text())
    ok = pytester.runpytest("--cg-demo", "none")
    ok.assert_outcomes(passed=3)
    bad = pytester.runpytest("--cg-demo", "global")
    bad.assert_outcomes(passed=1, failed=2)
    bad.stdout.fnmatch_lines(["*first failure at step 4*"])
    skipped = pytester.runpytest()
    skipped.assert_outcomes(skipped=3)
