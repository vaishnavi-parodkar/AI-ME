// Pure helpers for exporting a conversation. Client-side only: nothing is sent to a server.

const LINK_LABELS = { github: "GitHub", live: "Live demo" };

export function slugify(text) {
  return String(text || "chat").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "chat";
}

/** Markdown for a conversation: title, date, Q/A pairs, and project cards as name + links. */
export function buildMarkdown({ title, name, date = new Date(), messages }) {
  const day = date.toISOString().slice(0, 10);
  const lines = [`# ${title || "Conversation"}`, "", `_Exported ${day}. AI answers generated only from ${name ? `${name}'s` : "the candidate's"} profile; may contain mistakes._`, ""];
  for (const m of messages) {
    if (!m || !m.content) continue;
    lines.push(m.role === "user" ? `**Q:** ${m.content.trim()}` : `**A:** ${m.content.trim()}`, "");
    if (m.role !== "user" && m.cards?.length) {
      lines.push("Projects mentioned:");
      for (const c of m.cards) {
        const links = Object.entries(c.links || {}).filter(([k, u]) => LINK_LABELS[k] && /^https?:\/\//i.test(u)).map(([k, u]) => `[${LINK_LABELS[k]}](${u})`);
        lines.push(`- ${c.name}${links.length ? ": " + links.join(", ") : ""}`);
      }
      lines.push("");
    }
  }
  return lines.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd() + "\n";
}

export function downloadText(filename, text, type = "text/markdown;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
