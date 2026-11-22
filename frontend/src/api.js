// All network access lives here.
const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

export const MAX_MESSAGE_CHARS = 1000;
export const MAX_JD_CHARS = 8000;

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function readError(res) {
  try {
    const body = await res.json();
    if (body && typeof body.error === "string") return body.error;
  } catch {
    /* not JSON */
  }
  if (res.status === 429) return "Too many requests right now. Please wait a moment and try again.";
  return "Something went wrong. Please try again.";
}

function wrapNetworkError(err) {
  if (err.name === "AbortError") throw err; // callers handle cancellation
  throw new ApiError(
    "I couldn't reach the server. It may be waking up (free hosting can take ~30s) - please try again.",
    0
  );
}

const PROFILE_CACHE_KEY = "ai-me-profile-v1";

/** Last profile the server returned, so the page can paint instantly on a cold backend. */
export function cachedProfile() {
  try {
    return JSON.parse(localStorage.getItem(PROFILE_CACHE_KEY) || "null");
  } catch {
    return null;
  }
}

export async function getPublicProfile(signal) {
  try {
    const res = await fetch(`${API_BASE}/profile/public`, { signal });
    if (!res.ok) return null;
    const data = await res.json();
    try {
      localStorage.setItem(PROFILE_CACHE_KEY, JSON.stringify(data));
    } catch {
      /* storage may be blocked: the cache is only a convenience */
    }
    return data;
  } catch {
    return null;
  }
}

/**
 * Stream a chat reply. The server sends NDJSON lines:
 *   {"type":"token","text":"..."} ... {"type":"cards","items":[...]} {"type":"followups","items":[...]} {"type":"done"} | {"type":"error","message":"..."}
 * onToken receives each text delta. Resolves when finished; throws ApiError on failure.
 */
export async function streamChat(messages, { onToken, onFollowups, onCards, signal }) {
  let res;
  try {
    res = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages }),
      signal,
    });
  } catch (err) {
    wrapNetworkError(err);
  }
  if (!res.ok) throw new ApiError(await readError(res), res.status);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;

  const handleLine = (line) => {
    if (!line.trim()) return;
    let ev;
    try {
      ev = JSON.parse(line);
    } catch {
      return;
    }
    if (ev.type === "token") onToken(ev.text);
    else if (ev.type === "cards") onCards?.(ev.items || []);
    else if (ev.type === "followups") onFollowups?.(ev.items || []);
    else if (ev.type === "done") finished = true;
    else if (ev.type === "error") throw new ApiError(ev.message || "The response was interrupted.", 200);
  };

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      lines.forEach(handleLine);
    }
    buffer += decoder.decode();
    handleLine(buffer);
  } catch (err) {
    if (err.name === "AbortError" || err instanceof ApiError) throw err;
    throw new ApiError("The connection was interrupted. Please try again.", 0);
  }
  if (!finished) throw new ApiError("The response was cut off. Please try again.", 0);
}

export async function matchJD(text, signal) {
  let res;
  try {
    res = await fetch(`${API_BASE}/match-jd`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_description: text }),
      signal,
    });
  } catch (err) {
    wrapNetworkError(err);
  }
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return res.json();
}

export async function matchJDFile(file, signal) {
  const form = new FormData();
  form.append("file", file);
  let res;
  try {
    res = await fetch(`${API_BASE}/match-jd/upload`, { method: "POST", body: form, signal });
  } catch (err) {
    wrapNetworkError(err);
  }
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return res.json();
}

/** Anonymous thumbs up/down. Sends only the rating (no message text); failures are ignored. */
export function sendFeedback(rating) {
  fetch(`${API_BASE}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rating }),
  }).catch(() => {});
}

/** True only if `url` really serves a PDF. (SPA hosts answer 200 + index.html for missing files, so check the type.) */
export async function probeResume(url, signal) {
  try {
    const res = await fetch(url, { method: "HEAD", signal });
    return res.ok && /pdf/i.test(res.headers.get("content-type") || "");
  } catch {
    return false;
  }
}
