// Read-only views of profile.json data (About / Experience / Skills). Plain text only: nothing here comes from model output.
const GROUP_LABELS = {
  languages: "Languages",
  frameworks_and_libraries: "Frameworks & libraries",
  tools_and_platforms: "Tools & platforms",
  databases: "Databases",
  other: "Other",
};

export function AboutView({ profile, onAsk }) {
  const { name, headline, summary, facts = [], links = {} } = profile || {};
  return (
    <section className="doc" aria-label="About">
      <h2>{name || "About"}</h2>
      {headline && <p className="doc-lead">{headline}</p>}
      {summary && <p>{summary}</p>}
      {facts.length > 0 && (
        <dl className="doc-facts">
          {facts.map((f) => (
            <div key={f.label}><dt>{f.label}</dt><dd>{f.value}</dd></div>
          ))}
        </dl>
      )}
      {Object.keys(links).length > 0 && (
        <p className="doc-links">
          {Object.entries(links).map(([k, v]) => <a key={k} href={v} target="_blank" rel="noopener noreferrer">{k}</a>)}
        </p>
      )}
      <button className="btn btn-primary" onClick={() => onAsk("Give me a 30-second summary of the candidate's background.")}>Ask the AI about this</button>
    </section>
  );
}

export function ExperienceView({ items = [], programs = [], onAsk }) {
  if (!items.length && !programs.length) return <section className="doc"><h2>Experience</h2><p className="muted">No experience listed yet.</p></section>;
  return (
    <section className="doc" aria-label="Experience">
      <h2>Experience</h2>
      {items.map((e, i) => (
        <article key={`${e.company}-${i}`} className="doc-item">
          <h3>{e.title} <span className="muted">@ {e.company}</span></h3>
          <p className="muted small">{[e.start && `${e.start} – ${e.end || "Present"}`, e.location].filter(Boolean).join(" · ")}</p>
          {e.highlights?.length > 0 && <ul>{e.highlights.map((h, j) => <li key={j}>{h}</li>)}</ul>}
          <button className="link-btn" onClick={() => onAsk(`What did the candidate do at ${e.company}?`)}>Ask about this →</button>
        </article>
      ))}
      {programs.length > 0 && (
        <>
          <h2>Virtual internships, programmes &amp; open source</h2>
          <p className="muted small">Real and documented, but not counted as work experience.</p>
          {programs.map((e, i) => (
            <article key={`${e.company}-${i}`} className="doc-item">
              <h3>{e.title} <span className="muted">@ {e.company}</span></h3>
              <p className="muted small">{[e.type, e.start && `${e.start} – ${e.end || "Present"}`].filter(Boolean).join(" · ")}</p>
              {e.highlights?.length > 0 && <ul>{e.highlights.map((h, j) => <li key={j}>{h}</li>)}</ul>}
              <button className="link-btn" onClick={() => onAsk(`What did the candidate do at ${e.company}?`)}>Ask about this →</button>
            </article>
          ))}
        </>
      )}
    </section>
  );
}

export function SkillsView({ skills = {}, onAsk }) {
  const groups = Object.entries(skills).filter(([, v]) => v?.length);
  return (
    <section className="doc" aria-label="Skills">
      <h2>Skills</h2>
      {groups.length === 0 && <p className="muted">No skills listed yet.</p>}
      {groups.map(([g, list]) => (
        <div key={g} className="doc-item">
          <h3>{GROUP_LABELS[g] || g}</h3>
          <ul className="chips-static">{list.map((s) => <li key={s}>{s}</li>)}</ul>
        </div>
      ))}
      <button className="link-btn" onClick={() => onAsk("What technologies has the candidate NOT worked with?")}>What is NOT on this list? →</button>
    </section>
  );
}
