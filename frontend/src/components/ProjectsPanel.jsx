import ProjectCard from "./ProjectCard.jsx";

export default function ProjectsPanel({ projects, onAsk }) {
  if (!projects?.length) return <p className="muted panel-empty">No projects are listed yet.</p>;
  return (
    <section className="grid-panel" aria-label="Projects">
      <div className="pgrid">
        {projects.map((p) => (
          <div key={p.name} className="pcell">
            <ProjectCard project={p} full />
            <button className="link-btn" onClick={() => onAsk(`Walk me through ${p.name}: what was built and with which stack?`)}>Ask the AI about this →</button>
          </div>
        ))}
      </div>
    </section>
  );
}
