import { useCallback, useEffect, useState } from "react";

// Conversation history lives ONLY in this browser (localStorage). Nothing is sent to the server.
const KEY = "ai-me-history-v2";
const MAX_CONVERSATIONS = 30;
const MAX_MESSAGES = 60;

const uid = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));

function read() {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(raw) ? raw.filter((c) => c && c.id && Array.isArray(c.messages)) : [];
  } catch {
    return [];
  }
}

function write(list) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
  } catch {
    /* storage full or unavailable: history just won't persist */
  }
}

function titleOf(messages) {
  const first = messages.find((m) => m.role === "user")?.content || "New chat";
  return first.length > 60 ? first.slice(0, 57) + "…" : first;
}

/** Strip UI-only/transient fields before saving. */
function clean(messages) {
  return messages
    .filter((m) => !m.error && m.content)
    .slice(-MAX_MESSAGES)
    .map(({ role, content, feedback, followups, cards }) => ({
      role,
      content,
      ...(feedback ? { feedback } : {}),
      ...(followups?.length ? { followups } : {}),
      ...(cards?.length ? { cards } : {}),
    }));
}

export default function useHistory() {
  const [convs, setConvs] = useState(read);
  const [activeId, setActiveId] = useState(null); // null = new chat (home screen)

  // keep tabs in sync
  useEffect(() => {
    const onStorage = (e) => e.key === KEY && setConvs(read());
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  /** Save the messages of a conversation (creates it on first save). Returns its id. */
  const save = useCallback((id, messages) => {
    const msgs = clean(messages);
    if (!msgs.length) return id;
    const convId = id || uid();
    setConvs((prev) => {
      const rest = prev.filter((c) => c.id !== convId);
      const next = [{ id: convId, title: titleOf(msgs), updatedAt: Date.now(), messages: msgs }, ...rest].slice(0, MAX_CONVERSATIONS);
      write(next);
      return next;
    });
    return convId;
  }, []);

  const remove = useCallback((id) => {
    setConvs((prev) => {
      const next = prev.filter((c) => c.id !== id);
      write(next);
      return next;
    });
    setActiveId((cur) => (cur === id ? null : cur));
  }, []);

  const clearAll = useCallback(() => {
    setConvs([]);
    write([]);
    setActiveId(null);
  }, []);

  return { convs, activeId, setActiveId, save, remove, clearAll };
}
