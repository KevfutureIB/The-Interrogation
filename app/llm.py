"""LLM backends. The engine only needs an async token stream."""

from __future__ import annotations

import asyncio
import os
from typing import AsyncIterator, Protocol


class LLM(Protocol):
    def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]: ...


class ClaudeLLM:
    """Streams suspect replies from the Claude API.

    Latency choices: low effort, a short max_tokens, a cached static system
    prompt, and per-turn game state sent as mid-conversation system messages so
    the cached prefix never changes.
    """

    def __init__(self, model: str | None = None, effort: str | None = None):
        import anthropic

        self.client = anthropic.AsyncAnthropic()
        self.model = model or os.getenv("SUSPECT_MODEL", "claude-opus-5-5")
        self.effort = effort or os.getenv("SUSPECT_EFFORT", "low")

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
        async with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=2048,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as s:
            async for text in s.text_stream:
                yield text


class OpenAICompatLLM:
    """Any OpenAI-compatible chat endpoint: LM Studio, Ollama, llama.cpp, or Gemini's compatibility API.

    Small local models and many chat templates (Gemma included) don't accept system messages in the
    middle of a conversation, so per-turn game state is folded into the detective's user message.
    """

    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None):
        import httpx

        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "local-model")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "lm-studio")
        self.max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "400"))
        self.reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", "none") or None
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0))

    @staticmethod
    def to_chat(system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "system":
                # Attach the game state to the user turn it follows.
                out[-1] = {**out[-1], "content": f"{out[-1]['content']}\n\n({m['content']})"}
            elif out[-1]["role"] == m["role"]:
                out[-1] = {**out[-1], "content": f"{out[-1]['content']}\n{m['content']}"}
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
        import json

        body = {"model": self.model, "messages": self.to_chat(system, messages), "stream": True,
                "max_tokens": self.max_tokens, "temperature": 0.8}
        if self.reasoning_effort:
            # Thinking adds seconds of silence on a phone call and can eat the whole token budget.
            body["reasoning_effort"] = self.reasoning_effort
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(3):
            async with self.http.stream("POST", f"{self.base_url}/chat/completions", json=body,
                                        headers=headers) as r:
                if r.status_code != 200:
                    detail = (await r.aread())[:300]
                    if r.status_code == 400 and "reasoning_effort" in body:
                        body.pop("reasoning_effort")  # server doesn't support it; retry without
                        self.reasoning_effort = None
                        continue
                    if r.status_code >= 500 and attempt < 2:  # e.g. model still loading
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    raise RuntimeError(f"LLM endpoint returned {r.status_code}: {detail!r}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta") or {}
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                    if delta.get("content"):  # reasoning tokens arrive in other fields and are skipped
                        yield delta["content"]
                return


def make_llm() -> "LLM":
    """Pick the backend from LLM_BACKEND: claude (default) or openai (LM Studio, Gemini, ...)."""
    backend = os.getenv("LLM_BACKEND", "claude").lower()
    if backend == "openai":
        return OpenAICompatLLM()
    return ClaudeLLM()


def default_mode() -> str:
    """Small models act out server decisions; strong models judge concessions themselves."""
    return os.getenv("CONCESSION_MODE") or ("server" if os.getenv("LLM_BACKEND", "claude").lower() == "openai" else "model")


async def complete(llm: "LLM", system: str, messages: list[dict]) -> str:
    """Non-streaming convenience wrapper used by evals."""
    return "".join([t async for t in llm.stream(system, messages)]).strip()


class ScriptedLLM:
    """Deterministic stand-in for tests and offline demos.

    `script` maps a lowercase trigger substring in the detective's last line to a
    reply. The first matching trigger wins; `default` is used otherwise.
    """

    def __init__(self, script: list[tuple[str, str]], default: str = "I've told you everything, detective.",
                 token_delay: float = 0.0):
        self.script = script
        self.default = default
        self.token_delay = token_delay
        self.calls: list[tuple[str, list[dict]]] = []

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
        self.calls.append((system, messages))
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        reply = next((r for trig, r in self.script if trig in str(last_user).lower()), self.default)
        for i in range(0, len(reply), 4):
            if self.token_delay:
                await asyncio.sleep(self.token_delay)
            yield reply[i:i + 4]
