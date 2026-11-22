"""AI Me - FastAPI backend.

Endpoints
  GET  /health            liveness + config sanity (no secrets)
  GET  /profile/public    name/headline/public links for the UI
  POST /chat              streaming (NDJSON) chat grounded in data/profile.json
  POST /feedback          {rating: up|down} -> 204 (anonymous, counted in logs)
  POST /match-jd          JSON {job_description} -> JDMatchResult
  POST /match-jd/upload   multipart PDF/DOCX    -> JDMatchResult
"""
from dotenv import load_dotenv

load_dotenv()  # must run before modules that read env at import time

import asyncio  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

import documents  # noqa: E402
import cards  # noqa: E402
from followups import MarkerFilter  # noqa: E402
import llm  # noqa: E402
from models import ChatRequest, FeedbackRequest, JDMatchRequest, JDMatchResult, MAX_JD_CHARS, PublicProfile  # noqa: E402
from prompts import candidate_name, load_profile, public_profile  # noqa: E402
from security import guard, rate_only  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ai_me")

ENABLE_DOCS = os.getenv("ENABLE_DOCS", "false").lower() == "true"
app = FastAPI(
    title="AI Me",
    version="1.0.0",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url=None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

# --------------------------------------------------------------------------- #
# CORS (fail closed: no env => no cross-origin access)
# --------------------------------------------------------------------------- #
origins = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if "*" in origins:
    log.warning("ALLOWED_ORIGINS contains '*': any website can call this API from a browser.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=600,
)


# --------------------------------------------------------------------------- #
# Body-size limit (pure ASGI so it also protects chunked uploads and doesn't
# interfere with streaming responses)
# --------------------------------------------------------------------------- #
class _TooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    JSON_LIMIT = 512 * 1024
    UPLOAD_LIMIT = documents.MAX_UPLOAD_BYTES + 256 * 1024

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        limit = self.UPLOAD_LIMIT if scope["path"].startswith("/match-jd/upload") else self.JSON_LIMIT
        declared = dict(scope["headers"]).get(b"content-length")
        started = False
        received = 0

        async def send_wrapper(message):
            nonlocal started
            started = True
            await send(message)

        async def receive_wrapper():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _TooLarge()
            return message

        async def reject():
            resp = JSONResponse({"error": "That request is too large."}, status_code=413)
            await resp(scope, receive, send)

        if declared and declared.isdigit() and int(declared) > limit:
            return await reject()
        try:
            await self.app(scope, receive_wrapper, send_wrapper)
        except _TooLarge:
            if not started:
                await reject()


app.add_middleware(BodySizeLimitMiddleware)


# --------------------------------------------------------------------------- #
# Error handling: friendly JSON, never a stack trace, never echo user input
# --------------------------------------------------------------------------- #
@app.exception_handler(StarletteHTTPException)
async def http_error(_: Request, exc: StarletteHTTPException):
    msg = exc.detail if isinstance(exc.detail, str) else "Something went wrong with that request."
    if exc.status_code == 404:
        msg = "Not found."
    elif exc.status_code == 405:
        msg = "That method isn't allowed here."
    return JSONResponse({"error": msg}, status_code=exc.status_code, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    msg = "That request wasn't valid. Please check your input and try again."
    for err in exc.errors():
        text = str(err.get("msg", ""))
        if text.startswith("Value error, "):
            msg = text[len("Value error, ") :]
            break
        if err.get("type") == "string_too_long":
            msg = f"Text is too long (max {err.get('ctx', {}).get('max_length', 'a few thousand')} characters)."
            break
        if err.get("type") == "string_too_short":
            msg = "Text is too short."
            break
        if err.get("type") == "missing":
            msg = "A required field is missing."
            break
    return JSONResponse({"error": msg}, status_code=422)


@app.exception_handler(llm.LLMError)
async def llm_error(_: Request, exc: llm.LLMError):
    return JSONResponse({"error": exc.message}, status_code=exc.status_code)


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("Unhandled error")  # full trace goes to server logs only
    return JSONResponse({"error": "Something went wrong on my side. Please try again."}, status_code=500)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health")
async def health():
    profile = load_profile()
    return {
        "status": "ok",
        "llm_configured": bool(llm.configured_keys() or llm.providers.configured()),
        "model": llm.configured_models()[0],
        "fallback": llm.status(),
        "profile_loaded": bool(profile.get("name")),
    }


@app.get("/profile/public", response_model=PublicProfile)
async def profile_public():
    return public_profile()


def _line(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


@app.post("/chat", dependencies=[Depends(guard)])
async def chat(req: ChatRequest):
    t0 = time.perf_counter()
    agen = llm.stream_chat(req.messages)
    # Pull the first token *before* committing to a 200 streaming response, so
    # connection / 429 / timeout failures return a proper HTTP error status.
    try:
        first = await agen.__anext__()
    except StopAsyncIteration:
        raise HTTPException(502, "The AI didn't produce an answer. Please try again.")
    except llm.LLMError as exc:
        raise HTTPException(exc.status_code, exc.message)
    ttft_ms = int((time.perf_counter() - t0) * 1000)

    async def events():
        flt = MarkerFilter()
        try:
            for piece in (first,):
                text = flt.feed(piece)
                if text:
                    yield _line({"type": "token", "text": text})
            async for piece in agen:
                text = flt.feed(piece)
                if text:
                    yield _line({"type": "token", "text": text})
            rest, found = flt.finish()
            if rest:
                yield _line({"type": "token", "text": rest})
            last_q = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
            items = cards.resolve_cards(found["cards"]) if cards.wanted(last_q) else []  # names -> profile data
            if items:
                yield _line({"type": "cards", "items": items})
            if found["followups"]:
                yield _line({"type": "followups", "items": found["followups"]})
            yield _line({"type": "done"})
            # Timing only: no message text, no IP, no identifiers.
            log.info("chat timing ttft_ms=%d total_ms=%d", ttft_ms, int((time.perf_counter() - t0) * 1000))
        except llm.LLMError as exc:  # stream broke midway: tell the client in-band
            yield _line({"type": "error", "message": exc.message})
        except asyncio.CancelledError:  # client disconnected / pressed Stop
            raise
        except Exception:  # noqa: BLE001
            log.exception("Stream failed")
            yield _line({"type": "error", "message": "The connection was interrupted. Please try again."})
        finally:
            await agen.aclose()

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/feedback", status_code=204, dependencies=[Depends(rate_only)])
async def feedback(req: FeedbackRequest):
    # No message text, IP or identifier is stored: just a log line you can count.
    log.info("feedback rating=%s", req.rating)


@app.post("/match-jd", response_model=JDMatchResult, dependencies=[Depends(guard)])
async def match_jd(req: JDMatchRequest):
    return await llm.match_job(req.job_description)


@app.post("/match-jd/upload", response_model=JDMatchResult, dependencies=[Depends(guard)])
async def match_jd_upload(file: UploadFile = File(...)):
    data = await documents.read_limited(file)
    text = await run_in_threadpool(documents.extract_text, file.filename or "", data)
    return await llm.match_job(text[:MAX_JD_CHARS])
