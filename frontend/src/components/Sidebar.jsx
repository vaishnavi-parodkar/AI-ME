import { useState } from "react";

function ago(ts) {
  const m = Math.round((Date.now() - ts) / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m}m ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.round(h / 24);
  return d === 1 ? "yesterday" : `${d}d ago`;
}

export default function Sidebar({ convs, activeId, onSelect, onNew, onDelete, onClearAll, open, onClose }) {
  const [confirmAll, setConfirmAll] = useState(false);
  return (
    <>
      {open && <div className="scrim" onClick={onClose} aria-hidden="true" />}
      <aside className={`sidebar ${open ? "open" : ""}`} aria-label="Chat history">
        <div className="sidebar-head">
          <button className="btn btn-primary new-btn" onClick={() => { onNew(); onClose(); }}>+ New chat</button>
          <button className="icon-btn sidebar-close" onClick={onClose} aria-label="Close history">✕</button>
        </div>
        <div className="sidebar-title">History</div>
        <ul className="conv-list">
          {convs.length === 0 && <li className="muted small conv-empty">Your conversations will show up here.</li>}
          {convs.map((c) => (
            <li key={c.id} className={c.id === activeId ? "conv active" : "conv"}>
              <button className="conv-main" onClick={() => { onSelect(c.id); onClose(); }} title={c.title}>
                <span className="conv-title">{c.title}</span>
                <span className="conv-meta">{ago(c.updatedAt)} · {c.messages.filter((m) => m.role === "user").length} Q</span>
              </button>
              <button className="conv-del" onClick={() => onDelete(c.id)} aria-label={`Delete conversation: ${c.title}`}>✕</button>
            </li>
          ))}
        </ul>
        <div className="sidebar-foot">
          <p className="muted small">Saved only in this browser. Not sent to anyone.</p>
          {convs.length > 0 && (
            confirmAll ? (
              <span className="small">Delete all?{" "}
                <button className="link-btn" onClick={() => { onClearAll(); setConfirmAll(false); }}>Yes</button>{" "}
                <button className="link-btn" onClick={() => setConfirmAll(false)}>No</button>
              </span>
            ) : (
              <button className="link-btn" onClick={() => setConfirmAll(true)}>Clear all history</button>
            )
          )}
        </div>
      </aside>
    </>
  );
}
