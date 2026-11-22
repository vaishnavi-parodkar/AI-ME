export default function Home({ profile, name, categories, quickActions, onAsk, busy, cta, onGoMatch }) {
  const first = name ? name.split(" ")[0] : "the candidate";
  return (
    <div className="home">
      <div className="hero">
        <div className="hero-logo" aria-hidden="true">{(name || "AI").split(" ").map((w) => w[0]).slice(0, 2).join("")}</div>
        <h2>Hi, I'm {first}'s AI representative.</h2>
        <p className="muted">Ask me about {first}'s projects, skills and experience. Every answer comes from {first}'s real profile, and I'll say so plainly when something isn't in it.</p>
      </div>

      {quickActions?.length > 0 && (
        <div className="qa" aria-label="Recruiter quick actions">
          {quickActions.map((a) => (
            <button key={a.label} className="qa-btn" onClick={() => onAsk(a.prompt)} disabled={busy}>{a.label}</button>
          ))}
        </div>
      )}

      {profile?.facts?.length > 0 && (
        <dl className="facts">
          {profile.facts.map((f) => (
            <div key={f.label} className="fact"><dt>{f.label}</dt><dd>{f.value}</dd></div>
          ))}
        </dl>
      )}

      {profile?.top_skills?.length > 0 && (
        <div className="chips chips-left" aria-label="Top skills">
          {profile.top_skills.map((s) => <span key={s} className="chip">{s}</span>)}
        </div>
      )}

      <div className="cats">
        {categories.map((c) => (
          <section key={c.title} className="cat">
            <h3>{c.title}</h3>
            {c.questions.map((q) => (
              <button key={q} className="q-btn" onClick={() => onAsk(q)} disabled={busy}>{q}</button>
            ))}
          </section>
        ))}
      </div>

      <div className="home-foot">
        <button className="link-btn strong" onClick={onGoMatch}>Have a job description? Check the fit →</button>
        {cta && <a href={cta.href} target="_blank" rel="noopener noreferrer">{cta.label} ↗</a>}
      </div>
    </div>
  );
}
