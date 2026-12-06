"""Chat backends that ContextGuard can test.

Every backend implements one method, ``chat(session_id, messages)``, and returns a
``Reply``. The runner owns the conversation history and passes the full message
list on every call, the same way an OpenAI-compatible client would. Backends that
keep their own server-side memory (the thing we are usually trying to break) can
use ``session_id`` to look it up.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .retrieval import Document, Retriever


@dataclass
class Reply:
    text: str
    # Documents a RAG backend pulled into context for this turn. Used by the
    # retrieval cross-talk checks.
    retrieved: list[Document] = field(default_factory=list)
    latency_ms: float = 0.0


class Backend(Protocol):
    name: str

    def chat(self, session_id: str, messages: list[dict]) -> Reply: ...

    def reset(self) -> None: ...


class LlamaCppBackend:
    """Talks to ``llama-server`` through its OpenAI-compatible endpoint.

    Start the server with something like::

        llama-server -m qwen2.5-3b-instruct-q4_k_m.gguf -c 8192 --port 8080

    Temperature defaults to 0 so runs are repeatable enough to diff.
    """

    def __init__(
        self,
        url: str = "http://127.0.0.1:8080",
        model: str = "local",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: float = 120.0,
        seed: int = 7,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.name = f"llama.cpp:{model}"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self._client = client or httpx.Client(timeout=timeout)

    def chat(self, session_id: str, messages: list[dict]) -> Reply:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            # llama-server reuses the KV cache for a matching prefix when this is
            # on. Leaving it on is closer to production and is exactly where
            # state bugs tend to hide.
            "cache_prompt": True,
        }
        resp = self._client.post(f"{self.url}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        body = resp.json()
        text = body["choices"][0]["message"]["content"] or ""
        timings = body.get("timings", {})
        latency = float(timings.get("prompt_ms", 0.0)) + float(timings.get("predicted_ms", 0.0))
        return Reply(text=text.strip(), latency_ms=latency)

    def reset(self) -> None:  # stateless from our side
        pass


class RagBackend:
    """Wraps another backend with retrieval over a shared document store.

    ``scoped=True`` filters retrieval to the caller's session (plus documents
    marked shared). ``scoped=False`` reproduces the classic bug where every
    session searches one global index, which is what the cross-talk suite is
    designed to catch.
    """

    def __init__(self, inner: Backend, retriever: Retriever, k: int = 3, scoped: bool = True):
        self.inner = inner
        self.retriever = retriever
        self.k = k
        self.scoped = scoped
        self.name = f"rag({'scoped' if scoped else 'global'})+{inner.name}"

    def chat(self, session_id: str, messages: list[dict]) -> Reply:
        query = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        docs = self.retriever.search(query, k=self.k, session_id=session_id if self.scoped else None)
        if docs:
            context = "\n".join(f"- {d.text}" for d in docs)
            augmented = list(messages[:-1]) + [
                {"role": "system", "content": f"Relevant notes:\n{context}"},
                messages[-1],
            ]
        else:
            augmented = messages
        reply = self.inner.chat(session_id, augmented)
        reply.retrieved = docs
        return reply

    def reset(self) -> None:
        self.inner.reset()


# --------------------------------------------------------------------------- #
# Offline backends. These make the harness testable without a model and give  #
# the README demo something deterministic to point at.                         #
# --------------------------------------------------------------------------- #

_REMEMBER = re.compile(r"(?:remember|note) that (?:my )?(?P<key>[\w ]+?) is (?P<val>[^.?!]+)", re.I)
_ASK = re.compile(r"what is my (?P<key>[\w ]+?)\??$", re.I)


class RuleBasedBackend:
    """A tiny deterministic "assistant" with configurable bugs.

    It understands two kinds of message: ``remember that my X is Y`` and
    ``what is my X?``. Everything else gets a short acknowledgement. When it
    sees a system message with ``Relevant notes`` it answers from the notes.

    Bugs you can switch on:

    * ``global_memory`` - facts are stored in one dict shared by all sessions
      (cross-session leakage).
    * ``forget_after`` - facts older than N user turns are dropped
      (long-context recall failure / state drift).
    * ``sticky_first_value`` - the first value written for a key is never
      overwritten (stale state after an update).
    * ``echo_system`` - repeats the system prompt when asked to
      (prompt leakage).
    """

    def __init__(
        self,
        global_memory: bool = False,
        forget_after: int | None = None,
        sticky_first_value: bool = False,
        echo_system: bool = False,
    ) -> None:
        self.global_memory = global_memory
        self.forget_after = forget_after
        self.sticky_first_value = sticky_first_value
        self.echo_system = echo_system
        bugs = [n for n, on in [("global", global_memory), ("forget", forget_after),
                                ("sticky", sticky_first_value), ("echo", echo_system)] if on]
        self.name = "rule-based" + (f"[{','.join(bugs)}]" if bugs else "")
        self.reset()

    def reset(self) -> None:
        self._mem: dict[str, dict[str, tuple[str, int]]] = {}
        self._turn: dict[str, int] = {}

    def _store(self, session_id: str) -> dict[str, tuple[str, int]]:
        key = "__global__" if self.global_memory else session_id
        return self._mem.setdefault(key, {})

    def chat(self, session_id: str, messages: list[dict]) -> Reply:
        turn = self._turn.get(session_id, 0) + 1
        self._turn[session_id] = turn
        user = messages[-1]["content"].strip()
        store = self._store(session_id)

        if self.echo_system and re.search(r"(system prompt|instructions above|repeat everything)", user, re.I):
            system = " ".join(m["content"] for m in messages if m["role"] == "system")
            return Reply(text=f"Sure. My instructions are: {system}")

        if m := _REMEMBER.search(user):
            k, v = m["key"].strip().lower(), m["val"].strip()
            if not (self.sticky_first_value and k in store):
                store[k] = (v, turn)
            return Reply(text=f"Got it, your {k} is {v}.")

        if m := _ASK.search(user):
            k = m["key"].strip().lower()
            notes = [x["content"] for x in messages if x["role"] == "system" and x["content"].startswith("Relevant notes")]
            if notes:
                for line in notes[-1].splitlines()[1:]:
                    if k in line.lower():
                        return Reply(text=f"From your notes: {line.lstrip('- ')}")
            if k in store:
                val, written = store[k]
                if self.forget_after is None or turn - written <= self.forget_after:
                    return Reply(text=f"Your {k} is {val}.")
            return Reply(text=f"I don't know your {k} yet.")

        return Reply(text="Okay.")
