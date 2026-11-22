"""Extra LLM providers used as fallbacks after Groq.

Every provider here speaks the OpenAI-compatible ``/chat/completions`` API (Gemini, OpenRouter, Mistral,
Hugging Face router, and any other compatible service), so one small httpx client covers all of them.

Configure with env vars (only providers that have a key AND a model are used):

    LLM_FALLBACK_PROVIDERS=gemini,openrouter,mistral,huggingface      # order = fallback order
    <NAME>_API_KEY=...            or  <NAME>_API_KEYS=key1,key2
    <NAME>_MODEL=...              (some providers have a default, see DEFAULTS)
    <NAME>_FALLBACK_MODELS=a,b    (optional)
    <NAME>_BASE_URL=...           (optional for known providers, REQUIRED for any other name)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

# name -> (base_url, default_model or "")
DEFAULTS: dict[str, tuple[str, str]] = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    "openrouter": ("https://openrouter.ai/api/v1", ""),          # free-model slugs change: set OPENROUTER_MODEL
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
    "huggingface": ("https://router.huggingface.co/v1", ""),     # set HUGGINGFACE_MODEL
}

_transport: httpx.AsyncBaseTransport | None = None  # tests inject a MockTransport here


class ProviderHTTPError(Exception):
    def __init__(self, status: int, retry_after: str | None = None, body: str = ""):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.retry_after = retry_after
        self.body = body


@dataclass
class ProviderConfig:
    name: str
    base_url: str
    keys: list[str]
    models: list[str] = field(default_factory=list)


def _split(v: str) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


def configured() -> list[ProviderConfig]:
    out: list[ProviderConfig] = []
    for name in _split(os.getenv("LLM_FALLBACK_PROVIDERS", "")):
        name = name.lower()
        env = name.upper().replace("-", "_")
        keys = list(dict.fromkeys(_split(os.getenv(f"{env}_API_KEYS", "")) + _split(os.getenv(f"{env}_API_KEY", ""))))
        default_url, default_model = DEFAULTS.get(name, ("", ""))
        base = os.getenv(f"{env}_BASE_URL", default_url).strip().rstrip("/")
        primary = os.getenv(f"{env}_MODEL", default_model).strip()
        models = list(dict.fromkeys([m for m in [primary, *_split(os.getenv(f"{env}_FALLBACK_MODELS", ""))] if m]))
        if keys and base and models:
            out.append(ProviderConfig(name, base, keys, models))
    return out


def _headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _payload(model: str, messages: list[dict], max_tokens: int, temperature: float, stream: bool) -> dict:
    return {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": stream}


async def stream_chat(cfg: ProviderConfig, model: str, key: str, messages: list[dict],
                      max_tokens: int, temperature: float, timeout: float) -> AsyncIterator[str]:
    url = f"{cfg.base_url}/chat/completions"
    async with httpx.AsyncClient(timeout=timeout, transport=_transport) as client:
        async with client.stream("POST", url, headers=_headers(key), json=_payload(model, messages, max_tokens, temperature, True)) as r:
            if r.status_code >= 400:
                body = (await r.aread()).decode("utf-8", "replace")[:200]
                raise ProviderHTTPError(r.status_code, r.headers.get("retry-after"), body)
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue                      # SSE comments / keep-alives
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    choices = json.loads(data).get("choices") or []
                except ValueError:
                    continue
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        yield delta


async def complete(cfg: ProviderConfig, model: str, key: str, messages: list[dict],
                   max_tokens: int, temperature: float, timeout: float) -> str:
    url = f"{cfg.base_url}/chat/completions"
    async with httpx.AsyncClient(timeout=timeout, transport=_transport) as client:
        r = await client.post(url, headers=_headers(key), json=_payload(model, messages, max_tokens, temperature, False))
    if r.status_code >= 400:
        raise ProviderHTTPError(r.status_code, r.headers.get("retry-after"), r.text[:200])
    try:
        return r.json()["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError):
        return ""
