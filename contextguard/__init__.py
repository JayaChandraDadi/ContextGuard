"""ContextGuard: contamination tests for small-language-model chat assistants.

Finds prompt leakage, state drift and retrieval cross-talk in multi-turn,
multi-session conversations, and reports the exact turn where each one starts.
"""

from .backends import LlamaCppBackend, RagBackend, Reply, RuleBasedBackend
from .retrieval import Document, Retriever
from .runner import CaseResult, RunResult, TurnResult, run, run_case
from .spec import load_suite, load_suites

__all__ = [
    "LlamaCppBackend", "RagBackend", "Reply", "RuleBasedBackend",
    "Document", "Retriever",
    "CaseResult", "RunResult", "TurnResult", "run", "run_case",
    "load_suite", "load_suites",
]
__version__ = "0.1.0"
