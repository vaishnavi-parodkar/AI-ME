"""Offline tests for the non-Groq fallback providers (httpx MockTransport, no network)."""
import asyncio
import json
import os
import sys
from pathlib import Path

os.environ["PROFILE_PATH"] = str(Path(__file__).parent / "fixtures" / "sample_profile.json")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import groq
import httpx
import pytest

import llm
import providers
from models import ChatMessage

REQ = httpx.Request("POST", "http://x")


def sse(*pieces):
    body = "".join("data: " + json.dumps({"choices": [{"delta": {"content": p}}]}) + "\n\n" for p in pieces)
    return ": keep-alive\n\n" + body + "data: [DONE]\n\n"


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in list(os.environ):
        if k.split("_")[0] in {"GROQ", "GEMINI", "MISTRAL", "OPENROUTER", "HUGGINGFACE", "UNOROUTER", "LLM"}:
            monkeypatch.delenv(k, raising=False)
    llm.reset_client()
    yield
    providers._transport = None
    llm.reset_client()


def collect():
    async def run():
        return [t async for t in llm.stream_chat([ChatMessage(role="user", content="hi")])]
    return asyncio.run(run())


def test_only_providers_with_key_and_model_are_used(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "gemini,openrouter,mistral,unorouter")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("OPENROUTER_API_KEY", "o")                 # no model -> skipped
    monkeypatch.setenv("UNOROUTER_API_KEY", "u")                  # unknown provider, no base url -> skipped
    monkeypatch.setenv("MISTRAL_API_KEYS", "m1,m2")
    cfgs = {c.name: c for c in providers.configured()}
    assert set(cfgs) == {"gemini", "mistral"}
    assert cfgs["gemini"].models == ["gemini-2.5-flash"] and cfgs["mistral"].keys == ["m1", "m2"]


def test_custom_openai_compatible_provider(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "unorouter")
    monkeypatch.setenv("UNOROUTER_API_KEY", "u")
    monkeypatch.setenv("UNOROUTER_BASE_URL", "https://example.test/v1/")
    monkeypatch.setenv("UNOROUTER_MODEL", "m1")
    monkeypatch.setenv("UNOROUTER_FALLBACK_MODELS", "m2")
    (c,) = providers.configured()
    assert c.base_url == "https://example.test/v1" and c.models == ["m1", "m2"]


def test_stream_parses_sse_and_sends_bearer_key(monkeypatch):
    seen = {}

    def handler(request):
        seen["auth"], seen["url"], seen["body"] = request.headers["authorization"], str(request.url), json.loads(request.content)
        return httpx.Response(200, text=sse("Hel", "lo"))

    providers._transport = httpx.MockTransport(handler)
    cfg = providers.ProviderConfig("gemini", "https://g.test/v1", ["k"], ["m"])

    async def run():
        return [t async for t in providers.stream_chat(cfg, "m", "k", [{"role": "user", "content": "x"}], 50, 0.2, 5)]

    assert "".join(asyncio.run(run())) == "Hello"
    assert seen["auth"] == "Bearer k" and seen["url"] == "https://g.test/v1/chat/completions"
    assert seen["body"]["stream"] is True and "reasoning_effort" not in seen["body"]


def test_chat_falls_back_from_groq_to_next_provider(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    monkeypatch.setenv("GROQ_MODEL", "g-big")
    monkeypatch.setenv("GROQ_FALLBACK_MODELS", "")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "gemini,mistral")
    monkeypatch.setenv("GEMINI_API_KEY", "gk2")
    monkeypatch.setenv("MISTRAL_API_KEY", "mk")
    calls = []

    class Boom:
        chat = type("Ch", (), {})()

    async def create(**kw):
        raise groq.RateLimitError("limit", response=httpx.Response(429, headers={"retry-after": "60"}, request=REQ), body=None)

    Boom.chat.completions = type("Co", (), {"create": staticmethod(create)})
    monkeypatch.setattr(llm, "get_client", lambda key=None: Boom)

    def handler(request):
        calls.append(request.url.host)
        if "generativelanguage" in request.url.host:
            return httpx.Response(429, headers={"retry-after": "60"}, text="quota")
        return httpx.Response(200, text=sse("from", " mistral"))

    providers._transport = httpx.MockTransport(handler)
    assert "".join(collect()) == "from mistral"
    assert calls == ["generativelanguage.googleapis.com", "api.mistral.ai"]
    calls.clear()
    collect()                                            # Gemini is cooling down now: skipped
    assert calls == ["api.mistral.ai"]


def test_works_without_any_groq_key(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "mk")
    providers._transport = httpx.MockTransport(lambda r: httpx.Response(200, text=sse("ok")))
    assert "".join(collect()) == "ok"


def test_nothing_configured_is_a_friendly_503():
    with pytest.raises(llm.LLMNotConfigured):
        collect()


def test_all_providers_failing_raises_friendly_error(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "mk")
    providers._transport = httpx.MockTransport(lambda r: httpx.Response(413, text="too large"))
    with pytest.raises(llm.LLMError):
        collect()


def test_json_completion_uses_fallback_provider(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "mk")
    providers._transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]}))
    assert asyncio.run(llm._complete_json([{"role": "user", "content": "x"}])) == '{"a": 1}'
