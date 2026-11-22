"""Offline tests for the Groq fallback chain and the follow-up stream filter."""
import asyncio
import os
import sys
from pathlib import Path

os.environ["PROFILE_PATH"] = str(Path(__file__).parent / "fixtures" / "sample_profile.json")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import groq
import httpx
import pytest

import llm
from followups import FollowupFilter
from models import ChatMessage

REQ = httpx.Request("POST", "http://x")


def rate_limited(retry_after="30"):
    return groq.RateLimitError("limit", response=httpx.Response(429, headers={"retry-after": retry_after}, request=REQ), body=None)


class FakeStream:
    def __init__(self, pieces):
        self.pieces = pieces

    def __aiter__(self):
        async def gen():
            for p in self.pieces:
                yield type("Ch", (), {"choices": [type("C", (), {"delta": type("D", (), {"content": p})})]})
        return gen()

    async def close(self):
        pass


class FakeClient:
    """Raises/streams per model name; records which models were tried."""

    def __init__(self, behaviour, log):
        self.behaviour, self.log = behaviour, log
        self.chat = type("Ch", (), {"completions": self})

    async def create(self, **kw):
        self.log.append(kw["model"])
        b = self.behaviour[kw["model"]]
        if isinstance(b, Exception):
            raise b
        return FakeStream(b)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEYS", "k1,k2")
    monkeypatch.setenv("GROQ_MODEL", "m-big")
    monkeypatch.setenv("GROQ_FALLBACK_MODELS", "m-small")
    llm.reset_client()
    yield
    llm.reset_client()


def collect(history=None):
    async def run():
        return [t async for t in llm.stream_chat(history or [ChatMessage(role="user", content="hi")])]
    return asyncio.run(run())


def test_falls_back_to_next_key_then_next_model(monkeypatch):
    tried = []
    behaviour = {"m-big": rate_limited(), "m-small": ["ok", "!"]}
    monkeypatch.setattr(llm, "get_client", lambda key=None: FakeClient(behaviour, tried))
    assert "".join(collect()) == "ok!"
    assert tried == ["m-big", "m-big", "m-small"]  # both keys on the big model, then the small one


def test_rate_limited_candidates_are_skipped_next_time(monkeypatch):
    tried = []
    behaviour = {"m-big": rate_limited("60"), "m-small": ["a"]}
    monkeypatch.setattr(llm, "get_client", lambda key=None: FakeClient(behaviour, tried))
    collect()
    tried.clear()
    collect()
    assert tried == ["m-small"]  # cooldown: no wasted call on the limited model


def test_all_exhausted_raises_friendly_rate_limit(monkeypatch):
    behaviour = {"m-big": rate_limited(), "m-small": rate_limited()}
    monkeypatch.setattr(llm, "get_client", lambda key=None: FakeClient(behaviour, []))
    with pytest.raises(llm.LLMRateLimited):
        collect()


def test_midstream_failure_does_not_switch_models(monkeypatch):
    class Boom(FakeStream):
        def __aiter__(self):
            async def gen():
                yield type("Ch", (), {"choices": [type("C", (), {"delta": type("D", (), {"content": "partial"})})]})
                raise groq.APIConnectionError(request=REQ)
            return gen()

    tried = []

    class C(FakeClient):
        async def create(self, **kw):
            tried.append(kw["model"])
            return Boom([])

    monkeypatch.setattr(llm, "get_client", lambda key=None: C({}, tried))
    out = []

    async def run():
        async for t in llm.stream_chat([ChatMessage(role="user", content="hi")]):
            out.append(t)

    with pytest.raises(llm.LLMError):
        asyncio.run(run())
    assert out == ["partial"] and tried == ["m-big"]


def test_single_key_env_still_works(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEYS")
    monkeypatch.setenv("GROQ_API_KEY", "only")
    assert llm.configured_keys() == ["only"]


# ---------- follow-up filter ----------
def run_filter(pieces):
    f, shown = FollowupFilter(), ""
    for p in pieces:
        shown += f.feed(p)
    rest, items = f.finish()
    return shown + rest, items


def test_followups_split_across_chunks():
    text = "Answer here.\n\n[[followups: What did she build? | Which stack? | Any gaps?]]"
    for size in (1, 3, 7, 1000):
        chunks = [text[i : i + size] for i in range(0, len(text), size)]
        shown, items = run_filter(chunks)
        assert shown == "Answer here." and items == ["What did she build?", "Which stack?", "Any gaps?"], size


def test_no_marker_passes_text_through_unchanged():
    shown, items = run_filter(["Hello ", "wor", "ld [not a marker]"])
    assert shown == "Hello world [not a marker]" and items == []


def test_unterminated_marker_is_hidden_and_capped():
    shown, items = run_filter(["Hi\n[[followups: a1 | b2 | c3 | d4 | e5"])
    assert shown == "Hi" and len(items) <= 3
