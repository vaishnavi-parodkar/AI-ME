import { useEffect, useState } from "react";
import ProjectCard from "./ProjectCard.jsx";
import { isHttpUrl, normUrl } from "../lib/urls.js";

// Tiny, safe renderer: **bold** and bullet lines. Builds React elements only (never dangerouslySetInnerHTML).
// Links: a URL in model text becomes clickable ONLY if it is one of the profile's own URLs (`allowed`);
// anything else (invented or altered links, emails) is shown as plain text.
const INLINE = /(\*\*[^*\n]+\*\*|https?:\/\/[^\s<>)]+|[\w.+-]+@[\w-]+\.[\w.-]+)/g;

function renderInline(text, keyPrefix, allowed) {
  return text.split(INLINE).map((part, i) => {
    if (!part) return null;
    const key = `${keyPrefix}-${i}`;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) return <strong key={key}>{part.slice(2, -2)}</strong>;
    if (/^https?:\/\//.test(part)) {
      const clean = part.replace(/[.,;:!?]+$/, "");
      const tail = part.slice(clean.length);
      if (!allowed?.has(normUrl(clean)) || !isHttpUrl(clean)) return part;
      return (
        <span key={key}>
          <a href={clean} target="_blank" rel="noopener noreferrer">{clean}</a>
          {tail}
        </span>
      );
    }
    return part;
  });
}

function renderRich(text, allowed) {
  const blocks = [];
  let list = null;
  text.split("\n").forEach((line, i) => {
    const m = line.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)$/);
    if (m) {
      if (!list) {
        list = [];
        blocks.push({ type: "ul", items: list, key: i });
      }
      list.push(m[1]);
    } else {
      list = null;
      blocks.push({ type: "p", text: line, key: i });
    }
  });
  return blocks.map((b) =>
    b.type === "ul" ? (
      <ul key={b.key}>{b.items.map((it, j) => <li key={j}>{renderInline(it, `${b.key}-${j}`, allowed)}</li>)}</ul>
    ) : b.text.trim() === "" ? (
      <div key={b.key} className="spacer" />
    ) : (
      <p key={b.key}>{renderInline(b.text, String(b.key), allowed)}</p>
    )
  );
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      /* ignore */
    }
    document.body.removeChild(ta);
    return ok;
  }
}

export default function MessageBubble({ message, streaming, onRetry, onRate, allowedUrls }) {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === "user";
  const waiting = streaming && !message.content && !message.error;

  async function handleCopy() {
    if (await copyText(message.content)) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }
  }

  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (!waiting) {
      setSlow(false);
      return undefined;
    }
    const t = setTimeout(() => setSlow(true), 8000);
    return () => clearTimeout(t);
  }, [waiting]);

  return (
    <div className={`row ${isUser ? "row-user" : "row-ai"}`}>
      {!isUser && <div className="avatar" aria-hidden="true">AI</div>}
      <div className="bubble-wrap">
        <div className={`bubble ${isUser ? "bubble-user" : "bubble-ai"} ${message.error ? "bubble-error" : ""}`}>
          {waiting ? (
            <span className="typing" role="status" aria-label={slow ? "Still thinking" : "AI is typing"}>
              <i /><i /><i />
              {slow && <span className="slow-note">Still thinking... the server may be waking up</span>}
            </span>
          ) : isUser ? (
            <p className="plain">{message.content}</p>
          ) : (
            <>
              {message.content && renderRich(message.content, allowedUrls)}
              {streaming && message.content && <span className="caret" aria-hidden="true" />}
              {message.stopped && <p className="note">Stopped.</p>}
              {message.error && <p className="note err">{message.error}</p>}
            </>
          )}
        </div>
        {!isUser && message.cards?.length > 0 && (
          <div className="cards-row" aria-label="Projects mentioned">
            {message.cards.map((c) => <ProjectCard key={c.name} project={c} />)}
          </div>
        )}
        {!isUser && message.content && !streaming && !message.error && (
          <div className="actions">
            <button className="link-btn" onClick={handleCopy} aria-label="Copy response">
              {copied ? "Copied" : "Copy"}
            </button>
            <button className={`link-btn vote ${message.feedback === "up" ? "on" : ""}`} disabled={!!message.feedback} onClick={() => onRate("up")} aria-label="Good answer" aria-pressed={message.feedback === "up"}>👍</button>
            <button className={`link-btn vote ${message.feedback === "down" ? "on" : ""}`} disabled={!!message.feedback} onClick={() => onRate("down")} aria-label="Bad answer" aria-pressed={message.feedback === "down"}>👎</button>
            {message.feedback && <span className="note thanks">Thanks for the feedback</span>}
          </div>
        )}
        {message.error && !streaming && (
          <button className="link-btn" onClick={onRetry}>↻ Retry</button>
        )}
      </div>
    </div>
  );
}
