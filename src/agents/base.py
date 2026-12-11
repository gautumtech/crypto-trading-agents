"""Model access for the agents, with a pluggable provider.

The whole system talks to a model through exactly three calls - a structured
answer, a prose answer, and a prose answer with web search. Keeping that surface
narrow is what lets the provider swap without touching a single agent: roles.py
and debate.py never import a vendor SDK.

Set `provider:` in config.yaml (or LLM_PROVIDER in .env) to "anthropic" or
"openai".
"""
from __future__ import annotations

import logging
import os
import re
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

#: Used when the configured model obviously belongs to the other provider.
DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "openai": "gpt-5.1"}


class ModelRefusal(RuntimeError):
    """The provider declined to answer."""


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #

class LLMBackend(ABC):
    """One provider. Implementations must be safe to share across threads -
    the committee runs two analysts concurrently."""

    name: str

    def __init__(self, model: str, effort: str):
        self.model = model
        self.effort = effort

    @abstractmethod
    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        """Return a validated instance of `schema`."""

    @abstractmethod
    def text(self, system: str, prompt: str) -> str:
        """Return plain prose."""

    @abstractmethod
    def search(self, system: str, prompt: str, max_searches: int) -> str:
        """Return prose, with server-side web search available."""


def _anthropic_supports_modern_surface(model: str) -> bool:
    """True when the model takes adaptive thinking, output_config.effort and the
    2026 web-search tool.

    Claude 4.6 and every 5.x model do. Haiku 4.5 and older predate all three:
    sending any of them returns a 400, so those models get the legacy surface
    (budget_tokens thinking, no effort, the 2025 web-search tool). An id that
    does not parse is assumed modern, so a future model is not downgraded.
    """
    m = re.search(r"-(\d+)-(\d+)$", model)
    if not m:
        return True
    return (int(m.group(1)), int(m.group(2))) >= (4, 6)


class AnthropicBackend(LLMBackend):
    name = "anthropic"

    def __init__(self, model: str, effort: str):
        super().__init__(model, effort)
        import anthropic

        # Resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth
        # login` profile - never hardcode a key.
        self._client = anthropic.Anthropic(max_retries=3, timeout=120.0)
        self._modern = _anthropic_supports_modern_surface(model)

    def _common(self, system: str) -> dict:
        common = {
            "model": self.model,
            "max_tokens": 8000,
            # A stable system prompt stays a cacheable prefix across cycles.
            "system": [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        if self._modern:
            common["thinking"] = {"type": "adaptive"}
            common["output_config"] = {"effort": self.effort}
        # Legacy models (Haiku 4.5 and older) reject adaptive thinking and
        # effort; they run without extended thinking, which also keeps this
        # cheap, fast tier cheap and fast.
        return common

    def _web_search_tool(self, max_searches: int) -> dict:
        # The 2026 tool (dynamic filtering) needs a 4.6+ model; older models
        # take the 2025 variant.
        tool_type = "web_search_20260209" if self._modern else "web_search_20250305"
        return {"type": tool_type, "name": "web_search", "max_uses": max_searches}

    @staticmethod
    def _guard(response, who: str) -> None:
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", "unknown")
            raise ModelRefusal(f"{who}: model declined to answer ({category})")

    @staticmethod
    def _text_of(response) -> str:
        return "\n".join(
            b.text for b in response.content if b.type == "text"
        ).strip()

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        response = self._client.messages.parse(
            **self._common(system),
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
        )
        self._guard(response, schema.__name__)
        if response.parsed_output is None:
            raise RuntimeError("no structured output returned")
        return response.parsed_output

    def text(self, system: str, prompt: str) -> str:
        response = self._client.messages.create(
            **self._common(system),
            messages=[{"role": "user", "content": prompt}],
        )
        self._guard(response, "text")
        return self._text_of(response)

    def search(self, system: str, prompt: str, max_searches: int) -> str:
        response = self._client.messages.create(
            **self._common(system),
            messages=[{"role": "user", "content": prompt}],
            tools=[self._web_search_tool(max_searches)],
        )
        self._guard(response, "search")
        return self._text_of(response)


class OpenAIBackend(LLMBackend):
    """OpenAI via the Responses API.

    `responses.parse(text_format=...)` gives the same validated-Pydantic
    guarantee the Anthropic path gets from `messages.parse`, and
    `tools=[{"type": "web_search"}]` covers the context analyst.
    """

    name = "openai"

    #: config.yaml uses Anthropic's effort vocabulary; OpenAI accepts the same
    #: words except that it has no direct equivalent for Anthropic's default.
    _EFFORT = {
        "low": "low", "medium": "medium", "high": "high",
        "xhigh": "xhigh", "max": "max",
    }

    def __init__(self, model: str, effort: str):
        super().__init__(model, effort)
        from openai import OpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set - add it to .env to use provider=openai"
            )
        # A reasoning model at high effort regularly thinks for several
        # minutes. At the SDK default the request times out mid-thought, gets
        # retried, and the work is paid for and thrown away - so the timeout
        # is generous and retries stay low.
        self._client = OpenAI(max_retries=2, timeout=600.0)

    def _common(self, system: str) -> dict:
        return {
            "model": self.model,
            "instructions": system,
            # Reasoning tokens are charged against this budget *before* any
            # answer is emitted. Too small and the model thinks until it hits
            # the ceiling and returns status=incomplete with nothing parsed,
            # which is a silent, billed failure. Our answers are small; the
            # headroom is for the thinking.
            "max_output_tokens": 32_000,
            "reasoning": {"effort": self._EFFORT.get(self.effort, "medium")},
        }

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        response = self._client.responses.parse(
            **self._common(system),
            input=prompt,
            text_format=schema,
        )
        parsed = response.output_parsed
        if parsed is None:
            # A refusal and a length cut-off both land here, and they need
            # opposite fixes - so report which one it was.
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", None)
            hint = (
                " - the model used its whole token budget on reasoning before "
                "answering; raise max_output_tokens or lower effort"
                if reason == "max_output_tokens"
                else ""
            )
            raise ModelRefusal(
                f"{schema.__name__}: no structured output "
                f"(status={getattr(response, 'status', '?')}"
                f"{f', reason={reason}' if reason else ''}){hint}"
            )
        return parsed

    def text(self, system: str, prompt: str) -> str:
        response = self._client.responses.create(
            **self._common(system), input=prompt
        )
        return (response.output_text or "").strip()

    def search(self, system: str, prompt: str, max_searches: int) -> str:
        # OpenAI has no per-request search budget, so max_searches is advisory
        # here; the prompt already asks for a short, focused brief.
        response = self._client.responses.create(
            **self._common(system),
            input=prompt,
            tools=[{"type": "web_search"}],
        )
        return (response.output_text or "").strip()


# --------------------------------------------------------------------------- #
# Backend construction
# --------------------------------------------------------------------------- #

_BACKENDS = {"anthropic": AnthropicBackend, "openai": OpenAIBackend}

#: Backends are cached per (provider, model, effort) so the HTTP connection
#: pool is reused across agents and cycles.
_cache: dict[tuple[str, str, str], LLMBackend] = {}


def resolve_model(provider: str, model: str) -> str:
    """Stop a Claude model id being sent to OpenAI and vice versa."""
    looks_anthropic = model.startswith("claude")
    mismatched = (provider == "openai" and looks_anthropic) or (
        provider == "anthropic" and not looks_anthropic
    )
    if mismatched:
        fallback = DEFAULT_MODELS[provider]
        log.warning(
            "model %r does not belong to provider %r - using %r instead. "
            "Set `model:` in config.yaml to silence this.",
            model, provider, fallback,
        )
        return fallback
    return model


def get_backend(provider: str, model: str, effort: str) -> LLMBackend:
    provider = (provider or "anthropic").lower()
    if provider not in _BACKENDS:
        raise ValueError(
            f"unknown provider {provider!r} - expected one of {sorted(_BACKENDS)}"
        )

    model = resolve_model(provider, model)
    key = (provider, model, effort)
    if key not in _cache:
        _cache[key] = _BACKENDS[provider](model, effort)
        log.info("LLM backend ready: %s / %s (effort %s)", provider, model, effort)
    return _cache[key]


def reset_backends() -> None:
    """Drop cached clients - used by tests."""
    _cache.clear()


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

class Agent:
    """One role in the trading committee.

    `system` is byte-stable per agent so the system prompt stays a cacheable
    prefix across cycles; only the per-instrument user message varies.
    """

    name: str = "agent"
    system: str = ""

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "high",
        provider: str = "anthropic",
    ):
        self.model = model
        self.effort = effort
        self.provider = provider

    @property
    def backend(self) -> LLMBackend:
        return get_backend(self.provider, self.model, self.effort)

    def ask_structured(self, prompt: str, schema: type[T]) -> T:
        try:
            return self.backend.structured(self.system, prompt, schema)
        except ModelRefusal as exc:
            raise ModelRefusal(f"{self.name}: {exc}") from exc

    def ask_text(self, prompt: str) -> str:
        return self.backend.text(self.system, prompt)

    def ask_with_search(self, prompt: str, max_searches: int = 4) -> str:
        return self.backend.search(self.system, prompt, max_searches)
