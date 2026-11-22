import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { cachedProfile, getPublicProfile, probeResume } from "./api.js";
import ChatWindow from "./components/ChatWindow.jsx";
import JDMatchPanel from "./components/JDMatchPanel.jsx";
import { AboutView, ExperienceView, SkillsView } from "./components/ProfileViews.jsx";
import ProjectsPanel from "./components/ProjectsPanel.jsx";
import ResumePanel from "./components/ResumePanel.jsx";
import Sidebar from "./components/Sidebar.jsx";
import { allowedUrlSet } from "./lib/urls.js";
import useHistory from "./hooks/useHistory.js";

const FALLBACK_ACTIONS = [
  { label: "Why hire?", prompt: "Why should we hire the candidate?" },
  { label: "Interview questions", prompt: "What interview questions should I ask the candidate?" },
  { label: "Strengths and honest gaps", prompt: "What are the candidate's biggest strengths and honest gaps?" },
  { label: "Best role fit", prompt: "What roles is the candidate the best fit for?" },
];

const FALLBACK_CATEGORIES = [
  { title: "Overview", questions: ["Give me a 30-second summary of the candidate's background."] },
  { title: "Skills", questions: ["What are the candidate's strongest technical skills, and where were they used?", "What technologies has the candidate NOT worked with?"] },
  { title: "Projects", questions: ["Which project best shows hands-on skills?"] },
  { title: "Role fit", questions: ["Would the candidate fit a junior full-stack role?", "What are the biggest gaps for a backend-heavy job?"] },
];

function useTheme() {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || "light");
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("theme", theme);
    } catch {
      /* storage may be unavailable */
    }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
}

export default function App() {
  const embed = useMemo(() => new URLSearchParams(window.location.search).get("embed") === "1", []);
  const [tab, setTab] = useState("chat");
  const [theme, toggleTheme] = useTheme();
  const [profile, setProfile] = useState(() => cachedProfile());
  const [fresh, setFresh] = useState(false); // true once the server has answered
  const [waking, setWaking] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [resumeOk, setResumeOk] = useState(false); // true only when the PDF really exists
  const [pendingAsk, setPendingAsk] = useState(null);
  const [chatKey, setChatKey] = useState(0); // bump to mount a fresh ChatWindow (switch / new chat)
  const { convs, activeId, setActiveId, save, remove, clearAll } = useHistory();
  const removed = useRef(new Set()); // ids deleted by the user must not be re-saved by a closing chat

  useEffect(() => {
    const c = new AbortController();
    const timer = setTimeout(() => setWaking(true), 3000);
    getPublicProfile(c.signal).then((p) => {
      clearTimeout(timer);
      setWaking(false);
      if (p) {
        setProfile(p);
        setFresh(true);
      }
    });
    return () => {
      clearTimeout(timer);
      c.abort();
    };
  }, []);

  const explorerItems = [
    { id: "chat", label: "AI chat", icon: "✦" },
    { id: "about", label: "About", icon: "ℹ" },
    { id: "projects", label: "Projects", icon: "▤" },
    { id: "experience", label: "Experience", icon: "⌘" },
    { id: "skills", label: "Skills", icon: "{}" },
    ...(resumeOk ? [{ id: "resume", label: "Resume", icon: "▣" }] : []),
    { id: "jd", label: "Job match", icon: "⚖" },
  ];
  // Arrow keys move between explorer entries (roving tab pattern).
  const onTabKey = (e) => {
    const keys = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    const i = explorerItems.findIndex((x) => x.id === tab);
    const next = explorerItems[(i + keys[e.key] + explorerItems.length) % explorerItems.length];
    setTab(next.id);
    document.getElementById(`tab-${next.id}`)?.focus();
  };

  const resumeUrl = profile?.resume_url || "/resume.pdf";
  useEffect(() => {
    const c = new AbortController();
    probeResume(resumeUrl, c.signal).then(setResumeOk);
    return () => c.abort();
  }, [resumeUrl]);

  const name = profile?.name || "";
  const allowedUrls = useMemo(() => allowedUrlSet(profile), [profile]);
  const quickActions = profile?.quick_actions?.length ? profile.quick_actions : FALLBACK_ACTIONS;
  const categories = profile?.categories?.length ? profile.categories : FALLBACK_CATEGORIES;
  const flat = useMemo(() => categories.flatMap((c) => c.questions), [categories]);
  const links = Object.entries(profile?.links || {});
  const pl = profile?.links || {};
  const cta = pl.calendar
    ? { href: pl.calendar, label: "Book a call" }
    : pl.linkedin
      ? { href: pl.linkedin, label: "Connect on LinkedIn" }
      : null;

  const onSave = useCallback(
    (id, messages) => {
      if (id && removed.current.has(id)) return id;
      const saved = save(id, messages);
      setActiveId(saved); // highlight only; the key stays the same so nothing remounts
      return saved;
    },
    [save, setActiveId]
  );

  const openConv = (id) => { setActiveId(id); setChatKey((k) => k + 1); setTab("chat"); };
  const newChat = () => { setActiveId(null); setChatKey((k) => k + 1); setTab("chat"); };
  const askFromTab = (q) => { setPendingAsk(q); setActiveId(null); setChatKey((k) => k + 1); setTab("chat"); };
  const deleteConv = (id) => {
    removed.current.add(id);
    remove(id);
    if (id === activeId) setChatKey((k) => k + 1);
  };
  const deleteAll = () => {
    convs.forEach((c) => removed.current.add(c.id));
    if (activeId) removed.current.add(activeId);
    clearAll();
    setChatKey((k) => k + 1);
  };

  const initial = convs.find((c) => c.id === activeId)?.messages || [];

  return (
    <div className={embed ? "app app-embed" : "app"}>
      <header className="header">
        <button className="brand" onClick={newChat} aria-label="Home: start a new chat">
          <div className="logo" aria-hidden="true">AI</div>
          <div>
            <h1>{name ? `AI ${name.split(" ")[0]}` : "AI Me"}</h1>
            {profile?.headline && <div className="muted small headline">{profile.headline}</div>}
          </div>
        </button>
        <div className="header-right">
          {links.length > 0 && (
            <nav className="links" aria-label="Profile links">
              {links.map(([k, v]) => <a key={k} href={v} target="_blank" rel="noopener noreferrer">{k}</a>)}
            </nav>
          )}
          {resumeOk && <a className="btn btn-ghost btn-sm header-resume" href={resumeUrl} download>Download resume</a>}
          {cta && <a className="btn btn-primary btn-sm header-cta" href={cta.href} target="_blank" rel="noopener noreferrer">{cta.label}</a>}
          <button className="icon-btn" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}>
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>

      {waking && !fresh && (
        <div className="banner" role="status">Waking up the server (free hosting, can take up to a minute)...</div>
      )}

      <div className="workbench">
      <nav className="explorer" role="tablist" aria-label="Explorer" aria-orientation="vertical">
        <div className="explorer-title" aria-hidden="true">EXPLORER</div>
        {explorerItems.map((it) => (
          <button key={it.id} role="tab" id={`tab-${it.id}`} aria-selected={tab === it.id} tabIndex={tab === it.id ? 0 : -1} className={tab === it.id ? "tab active" : "tab"} onClick={() => setTab(it.id)} onKeyDown={onTabKey}>
            <span className="tab-icon" aria-hidden="true">{it.icon}</span><span className="tab-label">{it.label}</span>
          </button>
        ))}
      </nav>

      <main className="main">
        <div hidden={tab !== "chat"} className="pane">
          <div className="chat-layout">
            <Sidebar
              convs={convs}
              activeId={activeId}
              onSelect={openConv}
              onNew={newChat}
              onDelete={deleteConv}
              onClearAll={deleteAll}
              open={drawer}
              onClose={() => setDrawer(false)}
            />
            <ChatWindow
              key={chatKey}
              convId={activeId}
              initial={initial}
              profile={profile}
              name={name}
              categories={categories}
              flat={flat}
              quickActions={quickActions}
              allowedUrls={allowedUrls}
              pendingAsk={pendingAsk}
              onAskConsumed={() => setPendingAsk(null)}
              cta={cta}
              onSave={onSave}
              onOpenHistory={() => setDrawer(true)}
              onNew={newChat}
              onGoMatch={() => setTab("jd")}
            />
          </div>
        </div>
        <div hidden={tab !== "projects"} className="pane pane-scroll"><ProjectsPanel projects={profile?.projects} onAsk={askFromTab} /></div>
        {resumeOk && <div hidden={tab !== "resume"} className="pane pane-scroll"><ResumePanel url={resumeUrl} name={name} /></div>}
        <div hidden={tab !== "about"} className="pane pane-scroll"><AboutView profile={profile} onAsk={askFromTab} /></div>
        <div hidden={tab !== "experience"} className="pane pane-scroll"><ExperienceView items={profile?.experience} programs={profile?.other_programs} onAsk={askFromTab} /></div>
        <div hidden={tab !== "skills"} className="pane pane-scroll"><SkillsView skills={profile?.skills} onAsk={askFromTab} /></div>
        <div hidden={tab !== "jd"} className="pane pane-scroll"><JDMatchPanel /></div>
      </main>
      </div>
      <footer className="statusbar" role="contentinfo">
        <span>AI answers come only from profile.json</span>
        <span className="statusbar-right">{fresh ? "● live" : "○ connecting"}</span>
      </footer>
    </div>
  );
}
