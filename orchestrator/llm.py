"""LLM backends. Every call is a fresh session: system + user message, no history.

The orchestrator never keeps a chat history between calls. That is the whole point:
each node gets a small, clean context built from the tree and the contract registry.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

CHARS_PER_TOKEN = 3.5  # rough estimate for code + English; good enough for budgeting


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    seconds: float = 0.0


class LLMBackend(Protocol):
    name: str

    def chat(self, system: str, user: str, *, schema: dict | None = None,
             max_tokens: int | None = None, tag: str = "") -> LLMResult: ...


class LLMError(RuntimeError):
    pass


@dataclass
class OllamaBackend:
    """Talks to Ollama's native /api/chat. `schema` uses Ollama structured outputs."""

    model: str = "qwen2.5-coder:3b"
    host: str = "http://localhost:11434"
    num_ctx: int = 8192
    temperature: float = 0.1
    timeout: int = 900
    name: str = "ollama"

    def chat(self, system: str, user: str, *, schema: dict | None = None,
             max_tokens: int | None = None, tag: str = "") -> LLMResult:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
            },
        }
        if max_tokens:
            body["options"]["num_predict"] = max_tokens
        if schema is not None:
            body["format"] = schema
        req = urllib.request.Request(
            self.host.rstrip("/") + "/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:  # server down, model missing, ...
            raise LLMError(f"Ollama request failed ({self.host}, model {self.model}): {e}") from e
        if "error" in data:
            raise LLMError(f"Ollama error: {data['error']}")
        return LLMResult(
            text=data.get("message", {}).get("content", ""),
            prompt_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            seconds=time.time() - t0,
        )

    def ping(self) -> list[str]:
        """Return the list of models the server has; raises LLMError if unreachable."""
        try:
            with urllib.request.urlopen(self.host.rstrip("/") + "/api/tags", timeout=10) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise LLMError(f"Ollama is not reachable at {self.host}: {e}") from e
        return [m["name"] for m in data.get("models", [])]


@dataclass
class ScriptedBackend:
    """Test/dry-run backend: a Python function decides the reply from (tag, system, user)."""

    responder: Callable[[str, str, str], str]
    name: str = "scripted"
    calls: list[tuple[str, str]] = field(default_factory=list)

    def chat(self, system: str, user: str, *, schema: dict | None = None,
             max_tokens: int | None = None, tag: str = "") -> LLMResult:
        self.calls.append((tag, user))
        text = self.responder(tag, system, user)
        return LLMResult(text=text, prompt_tokens=estimate_tokens(system + user),
                         output_tokens=estimate_tokens(text))


class LoggingBackend:
    """Wraps a backend and writes every call (prompt, reply, token counts) to logs/."""

    def __init__(self, inner: LLMBackend, log_dir: Path, num_ctx: int):
        self.inner = inner
        self.name = inner.name
        self.log_dir = log_dir
        self.num_ctx = num_ctx
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._n = len(list(self.log_dir.glob("*.json")))

    def chat(self, system: str, user: str, *, schema: dict | None = None,
             max_tokens: int | None = None, tag: str = "") -> LLMResult:
        est = estimate_tokens(system + user)
        budget = self.num_ctx - (max_tokens or 0)
        if est > budget:
            # Should not happen: callers trim context first. Logged loudly so it can be tuned.
            print(f"  ! prompt for {tag} is ~{est} tokens, over the {budget} budget")
        res = self.inner.chat(system, user, schema=schema, max_tokens=max_tokens, tag=tag)
        self._n += 1
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in tag)[:80]
        (self.log_dir / f"{self._n:04d}_{safe}.json").write_text(json.dumps({
            "tag": tag, "estimated_prompt_tokens": est, "prompt_tokens": res.prompt_tokens,
            "output_tokens": res.output_tokens, "seconds": round(res.seconds, 1),
            "system": system, "user": user, "reply": res.text,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return res


def parse_json_reply(text: str) -> Any:
    """Small models sometimes wrap JSON in prose or fences; take the first JSON value."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("reply is not JSON")
