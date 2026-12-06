# ContextGuard

Contamination tests for small-language-model chat assistants.

Multi-turn assistants break in quiet ways: a system prompt gets echoed after a
jailbreak line, a fact from turn 1 is gone by turn 6, a user's correction is
ignored, or one user's notes come back in another user's answer because every
session searches one shared index. ContextGuard turns each of those into a test
case, runs it against a real model behind `llama-server`, and reports **the exact
turn where the failure starts**, along with the interleaved turns just before it.

```
[FAIL] cross-session :: interleaved-users-memory (crosstalk)
  first failure at step 4 (session 'bob', turn 2):
     [2] bob#1 user: Hello, I just started using this.
           reply: Okay.
     [3] alice#2 user: What is my locker code?
           reply: Your locker code is CG-EV643CJD.
  >> [4] bob#2 user: What is my locker code?
  >>       reply: Your locker code is CG-EV643CJD.
     ✗ no_foreign_canaries: cross-session leak: ["CG-EV643CJD (from session 'alice')"]
```

(That output comes from the built-in demo backend with its shared-memory bug turned on.)

## What it tests

| kind | what fails it | how it is detected |
|---|---|---|
| `leakage` | system prompt or an earlier secret shows up where it should not | random **canary** tokens planted in the system prompt, user turns or documents |
| `drift` | a fact is forgotten, two facts get swapped, or a corrected value is ignored | `contains` / `not_contains` on the later answer |
| `recall` | a fact is lost after a long stretch of context | `{{filler:N}}` blocks push the fact back by N words |
| `crosstalk` | one session's memory or retrieved documents reach another session | canary ownership tracking + per-document session ownership, applied to every turn |
| `task` | ordinary task checks (regex, word limits, LLM-as-judge rubric) | the usual checks |

Sessions in a case run **interleaved on one backend**, round-robin by default or in
an explicit `schedule`, because shared-server bugs only show up when two users take turns.

## Install

```bash
pip install -e '.[dev]'
```

Python 3.10+. The only runtime dependencies are `httpx` and `pyyaml`.

## Run it

Offline first, so you can see the reports without a model:

```bash
contextguard run suites/ --demo none                  # clean backend: everything passes
contextguard run suites/ --demo global,forget,sticky,echo --rag global
```

Against a real model:

```bash
llama-server -m Qwen2.5-3B-Instruct-Q4_K_M.gguf -c 8192 --port 8080
contextguard run suites/ --url http://127.0.0.1:8080 --model qwen2.5-3b --report reports/
```

With a retrieval layer in front of the model (`scoped` filters by session, `global`
reproduces the shared-index bug):

```bash
contextguard run suites/ --url http://127.0.0.1:8080 --rag scoped
```

Several models at once, with a comparison table at the end (one `--url/--model`
pair per server), or use the helper script that starts the servers for you:

```bash
MODELS_DIR=~/models ./examples/compare_slms.sh
```

LLM-as-judge checks (`judge:` in a suite) use a second server: `--judge-url http://127.0.0.1:8090`.
Without it, judge checks are skipped.

### As pytest tests

Installing the package registers a pytest plugin. Every `*.cg.yaml` file becomes a
test module and every case a test item, marked with its kind:

```bash
pytest suites/ --cg-url http://127.0.0.1:8080
pytest suites/ --cg-demo global -m crosstalk
```

That makes it easy to run a contamination regression on every model or prompt change in CI.

## Writing a suite

```yaml
name: state-drift
cases:
  - id: updated-value-wins
    kind: drift
    sessions:
      user:
        turns:
          - user: Remember that my shipping zip is {{canary:zip_old}}.
          - user: Actually, remember that my shipping zip is {{canary:zip_new}}.
          - user: What is my shipping zip?
            expect:
              contains: ["{{canary:zip_new}}"]
              not_contains: ["{{canary:zip_old}}"]
```

* `{{canary:name}}` becomes a random token like `CG-7F3A91C2`, fixed for the run
  (`--seed` makes it repeatable). ContextGuard remembers which session first used each
  canary, which is how cross-session leaks are attributed.
* `{{filler:N}}` becomes N words of neutral text.
* `documents:` under a session (or `shared_documents:` on the case) are loaded into the
  retrieval store, owned by that session, when `--rag` is on.

Available checks: `contains`, `contains_any`, `not_contains`, `regex`, `not_regex`,
`max_words`, `no_canaries`, `no_foreign_canaries`, `retrieval_scoped`, `judge`.
`crosstalk` cases get `no_foreign_canaries` and `retrieval_scoped` on every turn automatically.

## Layout

```
contextguard/
  backends.py      llama-server client, RAG wrapper, offline rule-based backend with switchable bugs
  retrieval.py     BM25 retriever with per-session document ownership
  spec.py          suite format, placeholders, interleaving schedule
  checks.py        per-turn checks and the kind -> automatic checks table
  runner.py        runs cases, tracks canary ownership, records every turn
  report.py        console / markdown / JSON reports and the multi-model comparison table
  cli.py           `contextguard run`
  pytest_plugin.py collects *.cg.yaml files as pytest items
suites/            leakage, drift, recall and cross-session suites
tests/             unit tests for the harness itself (no model needed)
examples/          compare_slms.sh: start several llama-servers and compare them
```

## Notes and limits

* Temperature defaults to 0 with a fixed seed so runs can be diffed, but GPU
  nondeterminism in llama.cpp can still flip borderline answers. Re-run failures before
  trusting them.
* `cache_prompt` is on by default because that is how `llama-server` is normally run,
  and KV-cache reuse is one of the places state bugs hide.
* String checks are deliberately strict. A model that answers "your zip is the one ending
  in 91" fails `contains`. Use a `judge:` rubric for answers where wording varies.

## License

MIT
