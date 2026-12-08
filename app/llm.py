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
