import { useEffect, useRef } from "react";
import { MAX_MESSAGE_CHARS } from "../api.js";

export default function ChatInput({ value, onChange, onSend, onStop, busy }) {
  const ref = useRef(null);

  // auto-grow textarea up to ~6 lines
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }, [value]);

  function onKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      if (!busy) onSend();
    }
  }

  const canSend = value.trim().length > 0 && !busy;
  const nearLimit = value.length > MAX_MESSAGE_CHARS * 0.85;

  return (
    <div className="composer">
      <textarea
        ref={ref}
        rows={1}
        value={value}
        maxLength={MAX_MESSAGE_CHARS}
        placeholder="Ask about skills, projects, experience…"
        aria-label="Message"
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
      />
      {busy ? (
        <button className="btn btn-stop" onClick={onStop} aria-label="Stop generating">Stop</button>
      ) : (
        <button className="btn btn-primary" onClick={onSend} disabled={!canSend} aria-label="Send message">Send</button>
      )}
      {nearLimit && <span className="counter">{value.length}/{MAX_MESSAGE_CHARS}</span>}
    </div>
  );
}
