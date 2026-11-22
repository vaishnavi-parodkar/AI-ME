export default function ResumePanel({ url, name }) {
  return (
    <section className="resume" aria-label="Resume">
      <div className="resume-bar">
        <strong>{name ? `${name}'s resume` : "Resume"}</strong>
        <a className="btn btn-primary btn-sm" href={url} download>Download PDF</a>
      </div>
      <object data={url} type="application/pdf" className="resume-frame" aria-label="Resume PDF preview">
        <p className="muted">Your browser can't preview PDFs here. <a href={url} target="_blank" rel="noopener noreferrer">Open the resume in a new tab</a>.</p>
      </object>
    </section>
  );
}
