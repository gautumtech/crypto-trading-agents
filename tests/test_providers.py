"""Provider abstraction: backend selection, model guarding, and the contract
each backend must satisfy.

No network and no API keys - the vendor clients are replaced with fakes.
"""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from src.agents import base
from src.agents.base import (
    DEFAULT_MODELS,
    Agent,
    LLMBackend,
    ModelRefusal,
    get_backend,
    resolve_model,
)


class Answer(BaseModel):
    verdict: str


@pytest.fixture(autouse=True)
def clean_backends():
    base.reset_backends()
    yield
    base.reset_backends()


# --------------------------------------------------------------------------- #
# Model / provider matching
# --------------------------------------------------------------------------- #

def test_matching_models_pass_through():
    assert resolve_model("anthropic", "claude-opus-5-5") == "claude-opus-5-5"
    assert resolve_model("openai", "gpt-5.1") == "gpt-5.1"


def test_claude_model_on_openai_falls_back():
    """A Claude id sent to OpenAI would 404 at request time - catch it early."""
    assert resolve_model("openai", "claude-opus-5-5") == DEFAULT_MODELS["openai"]


def test_gpt_model_on_anthropic_falls_back():
    assert resolve_model("anthropic", "gpt-5.1") == DEFAULT_MODELS["anthropic"]


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="unknown provider"):
        get_backend("llama", "whatever", "high")


# --------------------------------------------------------------------------- #
# Backend contract
# --------------------------------------------------------------------------- #

class FakeBackend(LLMBackend):
    name = "fake"

    def __init__(self, model="m", effort="low"):
        super().__init__(model, effort)
        self.calls: list[tuple[str, str]] = []

    def structured(self, system, prompt, schema):
        self.calls.append(("structured", prompt))
        return schema(verdict="ok")

    def text(self, system, prompt):
        self.calls.append(("text", prompt))
        return "prose"

    def search(self, system, prompt, max_searches):
        self.calls.append(("search", prompt))
        return "searched prose"


def test_agent_delegates_all_three_calls(monkeypatch):
    fake = FakeBackend()
    monkeypatch.setattr(base, "get_backend", lambda *a, **k: fake)

    agent = Agent(model="m", effort="low", provider="fake")
    agent.name = "tester"
    agent.system = "sys"

    assert agent.ask_structured("p1", Answer).verdict == "ok"
    assert agent.ask_text("p2") == "prose"
    assert agent.ask_with_search("p3") == "searched prose"
    assert [c[0] for c in fake.calls] == ["structured", "text", "search"]


def test_refusal_is_labelled_with_the_agent_name(monkeypatch):
    class Refusing(FakeBackend):
        def structured(self, system, prompt, schema):
            raise ModelRefusal("declined")

    monkeypatch.setattr(base, "get_backend", lambda *a, **k: Refusing())
    agent = Agent(provider="fake")
    agent.name = "risk_manager"

    with pytest.raises(ModelRefusal, match="risk_manager"):
        agent.ask_structured("p", Answer)


def test_backends_are_cached_per_configuration(monkeypatch):
    built = []

    class Counting(FakeBackend):
        def __init__(self, model, effort):
            super().__init__(model, effort)
            built.append((model, effort))

    monkeypatch.setitem(base._BACKENDS, "fake", Counting)

    get_backend("fake", "gpt-5.1", "high")
    get_backend("fake", "gpt-5.1", "high")
    assert len(built) == 1, "same config must reuse the cached client"

    get_backend("fake", "gpt-5.1", "low")
    assert len(built) == 2, "a different effort needs its own backend"


# --------------------------------------------------------------------------- #
# OpenAI backend wiring (client faked - no network, no key)
# --------------------------------------------------------------------------- #

class FakeResponses:
    def __init__(self):
        self.last: dict = {}

    def parse(self, **kw):
        self.last = kw
        schema = kw["text_format"]
        return type("R", (), {"output_parsed": schema(verdict="parsed"),
                              "status": "completed"})()

    def create(self, **kw):
        self.last = kw
        return type("R", (), {"output_text": "  openai prose  "})()


@pytest.fixture
def openai_backend(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    responses = FakeResponses()

    class FakeClient:
        def __init__(self, **kw):
            self.responses = responses

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    backend = base.OpenAIBackend("gpt-5.1", "high")
    return backend, responses


def test_openai_structured_returns_validated_model(openai_backend):
    backend, responses = openai_backend
    out = backend.structured("sys", "prompt", Answer)

    assert out.verdict == "parsed"
    assert responses.last["model"] == "gpt-5.1"
    assert responses.last["instructions"] == "sys"
    assert responses.last["input"] == "prompt"
    assert responses.last["reasoning"] == {"effort": "high"}


def test_openai_text_is_stripped(openai_backend):
    backend, _ = openai_backend
    assert backend.text("sys", "p") == "openai prose"


def test_openai_search_declares_the_web_search_tool(openai_backend):
    backend, responses = openai_backend
    backend.search("sys", "p", 4)
    assert responses.last["tools"] == [{"type": "web_search"}]


def test_openai_missing_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        base.OpenAIBackend("gpt-5.1", "high")


def test_openai_unparsed_output_raises_refusal(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    class NoParse:
        def parse(self, **kw):
            return type("R", (), {"output_parsed": None, "status": "incomplete"})()

    class FakeClient:
        def __init__(self, **kw):
            self.responses = NoParse()

    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeClient)

    with pytest.raises(ModelRefusal):
        base.OpenAIBackend("gpt-5.1", "high").structured("s", "p", Answer)


def test_effort_maps_to_a_valid_openai_value(openai_backend):
    backend, _ = openai_backend
    for effort in ("low", "medium", "high", "xhigh", "max"):
        backend.effort = effort
        assert backend._common("s")["reasoning"]["effort"] == effort

    backend.effort = "nonsense"
    assert backend._common("s")["reasoning"]["effort"] == "medium"


# --------------------------------------------------------------------------- #
# Anthropic model surface (Haiku 4.5 is pre-4.6 and needs the legacy params)
# --------------------------------------------------------------------------- #

def test_modern_surface_detection():
    from src.agents.base import _anthropic_supports_modern_surface as modern
    # 4.6 and all 5.x take adaptive thinking + effort + the 2026 web tool.
    assert modern("claude-opus-5-5")
    assert modern("claude-sonnet-4-6")
    assert modern("claude-haiku-5-5")
    assert modern("claude-fable-5-2")
    # Haiku 4.5 and older predate all three.
    assert not modern("claude-haiku-4-5")
    assert not modern("claude-sonnet-4-5")
    assert not modern("claude-opus-4-5")
    # An unparseable / future id is assumed modern, never downgraded.
    assert modern("claude-future-model")


def _fake_anthropic_backend(monkeypatch, model):
    """Build an AnthropicBackend with the vendor client stubbed out."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    class FakeClient:
        def __init__(self, **kw):
            pass

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    return base.AnthropicBackend(model, "medium")


def test_haiku45_common_omits_adaptive_and_effort(monkeypatch):
    b = _fake_anthropic_backend(monkeypatch, "claude-haiku-4-5")
    common = b._common("sys")
    assert "thinking" not in common       # adaptive would 400 on Haiku 4.5
    assert "output_config" not in common  # effort would 400 on Haiku 4.5
    assert common["model"] == "claude-haiku-4-5"


def test_modern_model_common_keeps_adaptive_and_effort(monkeypatch):
    b = _fake_anthropic_backend(monkeypatch, "claude-opus-5-5")
    common = b._common("sys")
    assert common["thinking"] == {"type": "adaptive"}
    assert common["output_config"] == {"effort": "medium"}


def test_web_search_tool_variant_follows_the_model(monkeypatch):
    legacy = _fake_anthropic_backend(monkeypatch, "claude-haiku-4-5")
    assert legacy._web_search_tool(3)["type"] == "web_search_20250305"
    modern = _fake_anthropic_backend(monkeypatch, "claude-opus-5-5")
    assert modern._web_search_tool(3)["type"] == "web_search_20260209"
