"""Async Groq wrapper with automatic fallback across models and API keys.

* Streaming: AsyncGroq, so streaming never blocks the event loop.
* Fallback: GROQ_MODEL is tried first, then GROQ_FALLBACK_MODELS; every model is
  tried with every key in GROQ_API_KEYS (comma separated; GROQ_API_KEY still works).
  Groq's free-tier token / request limits are per model, so falling back to a
  second model gives you a second budget. A candidate that hits a rate limit is
  put on a cooldown (using Retry-After) so later requests skip it.
* For chat, fallback happens only before the first token is streamed (after
  that, switching model would splice two different answers together).
* Every SDK exception becomes a small LLMError with a friendly message.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import AsyncIterator

import groq
import httpx
from groq import AsyncGroq
from pydantic import ValidationError

import providers
import requirements_norm as rn
from models import ChatMessage, JDLLMOutput, JDMatchResult, JDRequirement
from prompts import (
    JSON_RETRY_NOTE,
    build_chat_system_prompt,
    build_chat_system_prompt_for,
    build_jd_system_prompt,
    grounding_tokens,
    load_profile,
    new_nonce,
    personal_blob,
    wrap_untrusted_jd,
)

log = logging.getLogger("ai_me.llm")

TIMEOUT = float(os.getenv("GROQ_TIMEOUT_SECONDS", "25"))
TEMPERATURE = 0.2
MAX_HISTORY = 8            # messages kept from the conversation
HISTORY_CLIP_CHARS = 900   # old assistant turns are clipped to save tokens (free tier = 8K TPM)
CHAT_MAX_TOKENS = 700      # includes (low) reasoning tokens for gpt-oss models
JD_MAX_TOKENS = 2400
MAX_COOLDOWN = 3600
DEFAULT_FALLBACKS = "openai/gpt-oss-20b,llama-3.3-70b-versatile,llama-3.1-8b-instant"


class LLMError(Exception):
    status_code = 502
    message = "The AI service had a problem. Please try again in a moment."

    def __init__(self, message: str | None = None):
        super().__init__(message or self.message)
        self.message = message or self.message


class LLMNotConfigured(LLMError):
    status_code = 503
    message = "The AI service is not configured yet. Please try again later."


class LLMRateLimited(LLMError):
    status_code = 429
    message = "The AI is receiving a lot of requests right now. Please wait a few seconds and try again."


class LLMTimeout(LLMError):
    status_code = 504
    message = "The AI took too long to respond. Please try again."


class LLMBadOutput(LLMError):
    status_code = 502
    message = "The AI returned an unreadable answer. Please try again."


# --------------------------------------------------------------------------- #
# Config: models x keys, with cooldowns
# --------------------------------------------------------------------------- #
def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def configured_keys() -> list[str]:
    keys = _split(os.getenv("GROQ_API_KEYS", "")) + _split(os.getenv("GROQ_API_KEY", ""))
    return list(dict.fromkeys(keys))


def configured_models() -> list[str]:
    primary = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    fallbacks = _split(os.getenv("GROQ_FALLBACK_MODELS", DEFAULT_FALLBACKS))
    return list(dict.fromkeys([primary, *fallbacks]))


_clients: dict[str, AsyncGroq] = {}
_cooldown: dict[tuple[str, int], float] = {}  # (model, key index) -> monotonic time it is usable again


def get_client(key: str | None = None) -> AsyncGroq:
    key = key or (configured_keys() or [""])[0]
    if not key:
        raise LLMNotConfigured()
    if key not in _clients:
        # max_retries=0: we do our own fallback, an SDK retry would just burn the same limit
        _clients[key] = AsyncGroq(api_key=key, timeout=TIMEOUT, max_retries=0)
    return _clients[key]


def reset_client() -> None:  # used by tests
    _clients.clear()
    _cooldown.clear()


def _candidates() -> list[tuple[str, int, str | None]]:
    """(model, key index, key) ordered: usable now first (primary model first), cooling last."""
    keys: list[str | None] = list(configured_keys()) or [None]
    now = time.monotonic()
    combos = [(m, i, k) for m in configured_models() for i, k in enumerate(keys)]
    ready = [c for c in combos if _cooldown.get((c[0], c[1]), 0) <= now]
    cooling = sorted((c for c in combos if c not in ready), key=lambda c: _cooldown[(c[0], c[1])])
    # If everything is cooling, still try the one that recovers soonest rather than failing outright.
    return ready or cooling[:1]


def _retry_after(exc: Exception) -> float:
    try:
        raw = exc.response.headers.get("retry-after")  # type: ignore[attr-defined]
        return min(float(raw), MAX_COOLDOWN) if raw else 30.0
    except Exception:  # noqa: BLE001
        return 30.0


def _park(model: str, key_idx: int, seconds: float) -> None:
    _cooldown[(model, key_idx)] = time.monotonic() + max(seconds, 1.0)


def _extra_candidates() -> list[tuple[providers.ProviderConfig, str, int, str]]:
    """Non-Groq fallbacks that are not cooling down, in LLM_FALLBACK_PROVIDERS order."""
    now = time.monotonic()
    out = []
    for cfg in providers.configured():
        for model in cfg.models:
            for i, k in enumerate(cfg.keys):
                if _cooldown.get((f"{cfg.name}:{model}", i), 0) <= now:
                    out.append((cfg, model, i, k))
    return out


def _groq_candidates() -> list[tuple[str, int, str | None]]:
    """Groq candidates; skipped entirely when Groq has no key but another provider is configured."""
    if configured_keys() or not providers.configured():
        return _candidates()
    return []


def _note_extra_failure(cfg: providers.ProviderConfig, model: str, idx: int, exc: Exception) -> None:
    name = f"{cfg.name}:{model}"
    if isinstance(exc, providers.ProviderHTTPError):
        if exc.status_code == 429:
            _park(name, idx, _retry_after_header(exc.retry_after))
        elif exc.status_code in (401, 403):
            _park(name, idx, MAX_COOLDOWN)
        elif exc.status_code == 404:
            _park(name, idx, 600.0)       # wrong model name: do not retry on every request
        elif exc.status_code >= 500:
            _park(name, idx, 15.0)
    elif isinstance(exc, httpx.TransportError):
        _park(name, idx, 15.0)
    log.warning("Fallback candidate failed (%s model=%s key#%d): %s", cfg.name, model, idx + 1,
                getattr(exc, "status_code", type(exc).__name__))


def _retry_after_header(raw: str | None) -> float:
    try:
        return min(float(raw), MAX_COOLDOWN) if raw else 30.0
    except ValueError:
        return 30.0


def status() -> dict:
    now = time.monotonic()
    return {
        "models": configured_models(),
        "keys": len(configured_keys()),
        "fallback_providers": [f"{c.name} ({', '.join(c.models)})" for c in providers.configured()],
        "cooling_down": sum(1 for t in _cooldown.values() if t > now),
    }


def translate_error(exc: Exception) -> LLMError:
    """Map any SDK / network exception to a friendly LLMError."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, providers.ProviderHTTPError):
        if exc.status_code == 429:
            return LLMRateLimited()
        if exc.status_code in (401, 403):
            log.error("Fallback provider auth problem (check its API key)")
            return LLMNotConfigured()
        log.error("Fallback provider HTTP error: %s", exc.status_code)
        return LLMError()
    if isinstance(exc, httpx.TimeoutException):
        return LLMTimeout()
    if isinstance(exc, httpx.TransportError):
        return LLMError("I couldn't reach the AI service. Please try again in a moment.")
    if isinstance(exc, groq.RateLimitError):
        return LLMRateLimited()
    if isinstance(exc, groq.APITimeoutError):
        return LLMTimeout()
    if isinstance(exc, groq.AuthenticationError | groq.PermissionDeniedError):
        log.error("Groq auth problem (check GROQ_API_KEY): %s", type(exc).__name__)
        return LLMNotConfigured()
    if isinstance(exc, groq.APIConnectionError):
        return LLMError("I couldn't reach the AI service. Please try again in a moment.")
    if isinstance(exc, groq.APIStatusError):
        log.error("Groq API status error: %s", exc.status_code)
        return LLMError()
    log.exception("Unexpected LLM error")
    return LLMError()


def _note_failure(model: str, key_idx: int, exc: Exception) -> None:
    """Log (without secrets) and put the candidate on cooldown where that makes sense."""
    kind = type(exc).__name__
    if isinstance(exc, groq.RateLimitError):
        _park(model, key_idx, _retry_after(exc))
    elif isinstance(exc, groq.AuthenticationError | groq.PermissionDeniedError):
        _park(model, key_idx, MAX_COOLDOWN)
    elif isinstance(exc, groq.APITimeoutError | groq.APIConnectionError | groq.InternalServerError):
        _park(model, key_idx, 15.0)
    log.warning("Groq candidate failed (model=%s key#%d): %s", model, key_idx + 1, kind)


def _worst(errors: list[LLMError]) -> LLMError:
    """Pick the most informative error to show when every candidate failed."""
    for cls in (LLMRateLimited, LLMTimeout, LLMNotConfigured):
        for e in errors:
            if isinstance(e, cls):
                return e
    return errors[-1] if errors else LLMError()


def _extra(model: str) -> dict:
    # gpt-oss models: keep reasoning short (faster, fewer tokens against the cap), never return it.
    if "gpt-oss" in model:
        return {"reasoning_effort": "low", "include_reasoning": False}
    return {}


# --------------------------------------------------------------------------- #
# Chat (streaming)
# --------------------------------------------------------------------------- #
def build_chat_messages(history: list[ChatMessage]) -> list[dict[str, str]]:
    trimmed = history[-MAX_HISTORY:]
    last_q = next((m.content for m in reversed(trimmed) if m.role == "user"), "")
    msgs: list[dict[str, str]] = [{"role": "system", "content": build_chat_system_prompt_for(last_q)}]
    for m in trimmed:
        content = m.content
        if m.role == "assistant" and len(content) > HISTORY_CLIP_CHARS:
            content = content[:HISTORY_CLIP_CHARS] + " …"
        msgs.append({"role": m.role, "content": content})
    return msgs


async def stream_chat(history: list[ChatMessage]) -> AsyncIterator[str]:
    """Yield text deltas. Falls back to the next model/key until the first token arrives.
    Raises LLMError subclasses (also mid-stream)."""
    messages = build_chat_messages(history)
    errors: list[LLMError] = []
    for model, idx, key in _groq_candidates():
        stream = None
        started = False
        try:
            client = get_client(key)
            stream = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=TEMPERATURE,
                max_completion_tokens=CHAT_MAX_TOKENS,
                stream=True,
                **_extra(model),
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    started = True
                    yield delta
            if started:
                return
            errors.append(LLMBadOutput("The AI didn't produce an answer. Please try again."))
            log.warning("Empty stream from model=%s", model)
        except LLMNotConfigured as exc:
            raise exc
        except Exception as exc:  # noqa: BLE001 - translated below
            if started:  # too late to switch models: tell the client the stream broke
                raise translate_error(exc) from exc
            _note_failure(model, idx, exc)
            errors.append(translate_error(exc))
        finally:
            if stream is not None:
                try:
                    await stream.close()
                except Exception:  # noqa: BLE001
                    pass
    for cfg, model, idx, key in _extra_candidates():   # other providers, only before the first token
        started = False
        try:
            async for delta in providers.stream_chat(cfg, model, key, messages, CHAT_MAX_TOKENS, TEMPERATURE, TIMEOUT):
                started = True
                yield delta
            if started:
                return
            errors.append(LLMBadOutput("The AI didn't produce an answer. Please try again."))
            log.warning("Empty stream from %s model=%s", cfg.name, model)
        except Exception as exc:  # noqa: BLE001
            if started:
                raise translate_error(exc) from exc
            _note_extra_failure(cfg, model, idx, exc)
            errors.append(translate_error(exc))
    raise _worst(errors)


# --------------------------------------------------------------------------- #
# Job match (JSON mode, with fallback)
# --------------------------------------------------------------------------- #
async def _complete_json(messages: list[dict[str, str]]) -> str:
    errors: list[LLMError] = []
    for model, idx, key in _groq_candidates():
        try:
            resp = await get_client(key).chat.completions.create(
                model=model,
                messages=messages,
                temperature=TEMPERATURE,
                max_completion_tokens=JD_MAX_TOKENS,
                response_format={"type": "json_object"},
                **_extra(model),
            )
            raw = resp.choices[0].message.content or ""
            if raw.strip():
                return raw
            errors.append(LLMBadOutput())
        except LLMNotConfigured:
            raise
        except Exception as exc:  # noqa: BLE001
            _note_failure(model, idx, exc)
            errors.append(translate_error(exc))
    for cfg, model, idx, key in _extra_candidates():
        try:
            raw = await providers.complete(cfg, model, key, messages, JD_MAX_TOKENS, TEMPERATURE, TIMEOUT)
            if raw.strip():
                return raw
            errors.append(LLMBadOutput())
        except Exception as exc:  # noqa: BLE001
            _note_extra_failure(cfg, model, idx, exc)
            errors.append(translate_error(exc))
    raise _worst(errors)


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_match_json(raw: str) -> JDLLMOutput:
    text = _FENCE_RE.sub("", raw.strip()).strip()
    if not text.startswith("{"):  # tolerate leading/trailing chatter
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("No JSON object found.")
        text = text[start : end + 1]
    return JDLLMOutput.model_validate(json.loads(text))


def ground_result(out: JDLLMOutput) -> JDMatchResult:
    """Server-side guard + scoring. The model extracts and best-guesses; this function decides.

    1. degree / experience / eligibility requirements are re-evaluated by requirements_norm from
       profile.json + the server clock (the model's status and evidence are replaced),
    2. skills listed in `not_experienced` are denied (alias aware: K8s == Kubernetes),
    3. any other met / partial claim needs evidence that exists in the profile (alias-normalised token
       match); a "met" skill must also name something the profile really has (or something that implies it),
    4. a concept appears once, in one bucket, with one canonical label.
    The score is then computed from the final statuses (JDMatchResult.from_requirements)."""
    profile = load_profile()
    on = rn.today()
    allowed = grounding_tokens()
    personal = rn.token_set(personal_blob())
    reqs: list[JDRequirement] = []
    seen: dict[tuple, int] = {}
    n_override = n_denied = n_demoted = 0

    for r in out.requirements:
        original = (r.original or r.requirement)[:80]
        text = (r.original or r.requirement).strip()  # the recruiter's words carry the numbers; never concatenate both
        ev = rn.evaluate_requirement(text, r.category, profile, on)
        if ev is None and r.original and r.original != r.requirement:
            ev = rn.evaluate_requirement(r.requirement, r.category, profile, on)
            text = r.requirement if ev else text
        if ev:
            n_override += int(ev.status != r.status)
            r = r.model_copy(update={"requirement": ev.label, "category": ev.category, "status": ev.status,
                                     "evidence": ev.evidence[:400], "priority": ev.priority or r.priority, "original": original})
            key = ev.key
        else:
            cat = r.category
            nx = rn.check_not_experienced(text, profile)
            if nx and nx[0] == "deny" and r.status != "missing":
                n_denied += 1
                r = r.model_copy(update={"status": "missing", "evidence": f"The profile lists no experience with: {nx[1]}"})
            elif nx and nx[0] == "conflict" and r.status == "met":
                r = r.model_copy(update={"status": "partial"})  # profile both lists it and denies experience: never "met"
            if r.status != "missing":
                pool = allowed | personal if cat == "other" else allowed  # personal text can only ground non-technical items
                ok = rn.grounded(r.evidence, pool) or rn.grounded(r.requirement, pool, 1.0)
                if ok and r.status == "met" and cat in ("skill", "experience"):
                    ok = rn.requirement_hit(r.requirement, pool)
                if not ok:
                    n_demoted += 1
                    log.info("Demoted ungrounded requirement: %s", r.requirement[:60])
                    r = r.model_copy(update={"status": "missing", "evidence": ""})
            r = r.model_copy(update={"original": original})
            key = rn.dedupe_key(r.requirement)
        if key in seen:  # same concept in different words: keep one, keep the stronger priority
            i = seen[key]
            if r.priority == "must" and reqs[i].priority != "must":
                reqs[i] = reqs[i].model_copy(update={"priority": "must"})
            continue
        seen[key] = len(reqs)
        reqs.append(r)
    log.info("JD grounding: requirements=%d overridden_by_rules=%d denied_not_experienced=%d demoted_ungrounded=%d",
             len(reqs), n_override, n_denied, n_demoted)
    return JDMatchResult.from_requirements(reqs, out)


async def match_job(job_description: str) -> JDMatchResult:
    nonce = new_nonce()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_jd_system_prompt(nonce)},
        {"role": "user", "content": wrap_untrusted_jd(job_description, nonce)},
    ]
    for attempt in (1, 2):  # one retry on invalid JSON
        raw = await _complete_json(messages)
        try:
            return ground_result(parse_match_json(raw))
        except (ValueError, ValidationError) as exc:
            problem = str(exc)[:300]
            log.warning("JD match output invalid (attempt %d): %s", attempt, type(exc).__name__)
            messages = messages[:2] + [
                {"role": "assistant", "content": raw[:2000]},
                {"role": "user", "content": JSON_RETRY_NOTE.format(problem=problem)},
            ]
    raise LLMBadOutput()
