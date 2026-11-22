import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { sendFeedback, streamChat } from "../api.js";
import MessageBubble from "./MessageBubble.jsx";
import ChatInput from "./ChatInput.jsx";
import Home from "./Home.jsx";
import { buildMarkdown, downloadText, slugify } from "../lib/exportChat.js";

const MAX_SENT = 40; // client-side cap; the server trims to the last 20 anyway
let nextId = 1;
const newId = () => nextId++;

/**
 * One conversation. Remounted (key) when the user switches conversation, so state is simple:
 * it starts from `initial`, and reports every settled change through `onSave`.
 */
export default function ChatWindow({ convId, initial, profile, name, categories, flat, quickActions, allowedUrls, cta, onSave, onOpenHistory, onNew, onGoMatch, pendingAsk, onAskConsumed }) {
  const [messages, setMessages] = useState(() => initial.map((m) => ({ ...m, id: newId() })));
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const idRef = useRef(convId);
  const abortRef = useRef(null);
  const scrollRef = useRef(null);
  const stickRef = useRef(true);
  const latest = useRef(messages);
  latest.current = messages;

  // Persist whenever a turn settles (not on every streamed token).
  useEffect(() => {
    if (busy || messages.length === 0) return;
    idRef.current = onSave(idRef.current, messages);
  }, [messages, busy]); // eslint-disable-line react-hooks/exhaustive-deps

  // Leaving mid-answer keeps what has streamed so far.
  useEffect(() => () => {
    abortRef.current?.abort();
    if (latest.current.length) onSave(idRef.current, latest.current);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  function onScroll() {
    const el = scrollRef.current;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  }

  // `base` is the conversation to continue from (lets Retry drop a failed turn first).
  const run = useCallback(async (base, content) => {
    const history = [...base.filter((m) => !m.error && m.content), { role: "user", content }]
      .slice(-MAX_SENT)
      .map(({ role, content }) => ({ role, content }));

    const aiId = newId();
    setMessages([...base.map(({ followups, ...m }) => m), { id: newId(), role: "user", content }, { id: aiId, role: "assistant", content: "" }]);
    setInput("");
    setBusy(true);
    stickRef.current = true;

    const controller = new AbortController();
    abortRef.current = controller;
    const patch = (fn) => setMessages((prev) => prev.map((m) => (m.id === aiId ? fn(m) : m)));

    try {
      await streamChat(history, {
        signal: controller.signal,
        onToken: (t) => patch((m) => ({ ...m, content: m.content + t })),
        onCards: (items) => patch((m) => ({ ...m, cards: items })),
        onFollowups: (items) => patch((m) => ({ ...m, followups: items })),
      });
    } catch (err) {
      if (err.name === "AbortError") {
        patch((m) => ({ ...m, stopped: true }));
        setMessages((prev) => prev.filter((m) => !(m.id === aiId && !m.content)));
      } else {
        patch((m) => ({ ...m, error: err.message || "Something went wrong." }));
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setBusy(false);
    }
  }, []);

  const send = useCallback(
    (text) => {
      const content = text.trim();
      if (content && !busy) run(messages, content);
    },
    [messages, busy, run]
  );

  function retry(id) {
    if (busy) return;
    const i = messages.findIndex((m) => m.id === id);
    const user = messages[i - 1];
    if (i < 1 || user?.role !== "user") return;
    run(messages.slice(0, i - 1), user.content);
  }

  function rate(id, rating) {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, feedback: rating } : m)));
    sendFeedback(rating);
  }

  function exportMd() {
    const title = messages.find((m) => m.role === "user")?.content.slice(0, 80) || "Conversation";
    downloadText(`${slugify(title)}.md`, buildMarkdown({ title, name, messages }));
  }

  const last = messages[messages.length - 1];
  const asked = useMemo(() => new Set(messages.filter((m) => m.role === "user").map((m) => m.content)), [messages]);
  // Prefer the follow-ups the model wrote for its last answer; fall back to unused starter questions.
  const chips = last?.role === "assistant" && last.followups?.length ? last.followups : flat.filter((s) => !asked.has(s)).slice(0, 3);
  const empty = messages.length === 0;

  // A question sent from another tab (e.g. "Ask the AI about this" on a project card).
  useEffect(() => {
    if (pendingAsk && !busy) {
      onAskConsumed?.();
      send(pendingAsk);
    }
  }, [pendingAsk]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <section className="chat" aria-label="Chat">
      <div className="chat-toolbar">
        <button className="link-btn toolbar-hist" onClick={onOpenHistory}>☰ History</button>
        <span className="muted toolbar-note">{empty ? `Answers come only from ${name ? `${name.split(" ")[0]}'s` : "the"} profile` : ""}</span>
        {!empty && (
          <span className="toolbar-actions">
            <button className="link-btn" onClick={exportMd} title="Download this conversation as Markdown">Download .md</button>
            <button className="link-btn" onClick={() => window.print()} title="Print or save as PDF">Print / PDF</button>
          </span>
        )}
        <button className="link-btn" onClick={onNew} disabled={empty}>+ New chat</button>
      </div>

      <div className="messages" ref={scrollRef} onScroll={onScroll} aria-live={empty ? "off" : "polite"}>
        {empty ? (
          <Home profile={profile} name={name} categories={categories} quickActions={quickActions} onAsk={send} busy={busy} cta={cta} onGoMatch={onGoMatch} />
        ) : (
          messages.map((m) => (
            <MessageBubble
              key={m.id}
              message={m}
              streaming={busy && m === last && m.role === "assistant"}
              onRetry={() => retry(m.id)}
              onRate={(r) => rate(m.id, r)}
              allowedUrls={allowedUrls}
            />
          ))
        )}
      </div>

      {!empty && !busy && chips.length > 0 && (
        <div className="followups" aria-label="Suggested questions">
          <span className="followups-label">Ask next</span>
          <div className="followups-row">
            {chips.map((s) => (
              <button key={s} className="chip chip-suggest" onClick={() => send(s)}>{s}</button>
            ))}
          </div>
        </div>
      )}

      {empty && quickActions?.length > 0 && (
        <div className="followups" aria-label="Quick actions">
          <span className="followups-label">Quick actions</span>
          <div className="followups-row">
            {quickActions.map((a) => (
              <button key={a.label} className="chip chip-suggest" onClick={() => send(a.prompt)} disabled={busy}>{a.label}</button>
            ))}
          </div>
        </div>
      )}

      <ChatInput value={input} onChange={setInput} onSend={() => send(input)} onStop={() => abortRef.current?.abort()} busy={busy} />
    </section>
  );
}
