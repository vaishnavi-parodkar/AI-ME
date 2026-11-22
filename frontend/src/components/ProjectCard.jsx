import { isHttpUrl } from "../lib/urls.js";

const LABELS = { github: "GitHub", live: "Live demo" };

/** A project, rendered from server data that was copied from profile.json. Buttons exist only when a URL does. */
export default function ProjectCard({ project, full = false }) {
  const links = Object.entries(project.links || {}).filter(([k, u]) => LABELS[k] && isHttpUrl(u));
  const tech = (project.technologies || []).slice(0, full ? 14 : 6);
  return (
    <article className={`pcard ${full ? "pcard-full" : ""}`}>
      <h4>{project.name}</h4>
      {project.description && <p className={full ? "pcard-desc" : "pcard-desc clamp"}>{project.description}</p>}
      {tech.length > 0 && (
        <div className="chips chips-left" aria-label="Technologies">
          {tech.map((t) => <span key={t} className="chip chip-sm">{t}</span>)}
        </div>
      )}
      {full && project.highlights?.length > 0 && (
        <ul className="pcard-hl">{project.highlights.map((h, i) => <li key={i}>{h}</li>)}</ul>
      )}
      {links.length > 0 && (
        <div className="pcard-actions">
          {links.map(([k, u]) => (
            <a key={k} className="btn btn-ghost btn-sm" href={u} target="_blank" rel="noopener noreferrer">{LABELS[k]} ↗</a>
          ))}
        </div>
      )}
    </article>
  );
}
