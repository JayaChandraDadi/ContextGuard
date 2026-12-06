"""Command line entry point.

Examples::

    # one model behind llama-server
    contextguard run suites/ --url http://127.0.0.1:8080 --model qwen2.5-3b

    # several models (one llama-server each), comparison table at the end
    contextguard run suites/ --url http://127.0.0.1:8080 --model llama3.2-3b \\
                             --url http://127.0.0.1:8081 --model phi3.5-mini

    # same, but put the session-scoped RAG layer in front of the model
    contextguard run suites/ --url http://127.0.0.1:8080 --rag scoped

    # no model at all: the deterministic demo backend with bugs switched on
    contextguard run suites/ --demo global,forget
"""

from __future__ import annotations

import argparse
import sys

from . import report
from .backends import Backend, LlamaCppBackend, RagBackend, RuleBasedBackend
from .retrieval import Retriever
from .runner import run
from .spec import KINDS, load_suites


def _demo_backend(spec: str) -> RuleBasedBackend:
    bugs = {b.strip() for b in spec.split(",") if b.strip() and b.strip() != "none"}
    unknown = bugs - {"global", "forget", "sticky", "echo"}
    if unknown:
        raise SystemExit(f"unknown demo bug(s): {sorted(unknown)}")
    return RuleBasedBackend(
        global_memory="global" in bugs,
        forget_after=3 if "forget" in bugs else None,
        sticky_first_value="sticky" in bugs,
        echo_system="echo" in bugs,
    )


def _backends(args) -> list[Backend]:
    if args.demo is not None:
        base: list[Backend] = [_demo_backend(args.demo)]
    else:
        urls = args.url or ["http://127.0.0.1:8080"]
        models = args.model or ["local"] * len(urls)
        if len(models) != len(urls):
            raise SystemExit("give one --model per --url")
        base = [LlamaCppBackend(u, m, max_tokens=args.max_tokens) for u, m in zip(urls, models)]
    if args.rag:
        return [RagBackend(b, Retriever(), k=args.k, scoped=args.rag == "scoped") for b in base]
    return base


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="contextguard", description="Contamination tests for SLM chat assistants.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run suites against one or more backends")
    r.add_argument("suites", nargs="+", help="suite files or directories")
    r.add_argument("--url", action="append", help="llama-server base URL (repeatable)")
    r.add_argument("--model", action="append", help="model label for the matching --url")
    r.add_argument("--demo", metavar="BUGS", help="use the offline rule-based backend; BUGS = none|global,forget,sticky,echo")
    r.add_argument("--rag", choices=["scoped", "global"], help="wrap backends in a retrieval layer")
    r.add_argument("-k", type=int, default=3, help="documents retrieved per turn with --rag")
    r.add_argument("--judge-url", help="llama-server URL for LLM-as-judge checks")
    r.add_argument("--kind", action="append", choices=sorted(KINDS), help="only run these case kinds")
    r.add_argument("--seed", type=int, help="fix canary values (useful for diffing reports)")
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--report", metavar="DIR", help="write markdown + JSON reports here")
    r.add_argument("-q", "--quiet", action="store_true", help="only print the summary")
    args = p.parse_args(argv)

    suites = load_suites(args.suites)
    judge = LlamaCppBackend(args.judge_url, "judge", max_tokens=32) if args.judge_url else None
    kinds = set(args.kind) if args.kind else None

    results = []
    for backend in _backends(args):
        res = run(suites, backend, judge=judge, seed=args.seed, kinds=kinds)
        results.append(res)
        text = report.console(res)
        print(text.splitlines()[-1] if args.quiet else text)
        if args.report:
            for path in report.write_reports(res, args.report):
                print(f"wrote {path}")
        print()
    if len(results) > 1:
        print(report.compare_table(results))
    return 0 if all(r.failed == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
