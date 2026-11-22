#!/usr/bin/env python3
"""Owner-only helper: turn YOUR resume (PDF/DOCX/TXT) into a DRAFT profile.

    python scripts/resume_to_profile.py path/to/resume.pdf

It writes backend/data/profile.draft.json and prints what differs from profile.json plus the
fields still missing. It NEVER touches profile.json: you review the draft and copy over what is right.

Why this is a local script and not a public upload feature: anything a visitor can upload that can
change what the bot says about you is a way for strangers to rewrite your profile. The public
site only *reads* profile.json. (The /match-jd upload is different: it only analyses a JD, it never
changes the profile.)

Safety: the model only extracts; every skill, company and school it returns must appear in the
resume text or it is dropped. Needs GROQ_API_KEY in backend/.env (the resume text is sent to Groq).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
PROFILE = BACKEND / "data" / "profile.json"
DRAFT = BACKEND / "data" / "profile.draft.json"

SKILL_GROUPS = ("languages", "frameworks_and_libraries", "tools_and_platforms", "databases", "other")
REQUIRED = ("name", "headline", "summary", "contact.email", "contact.linkedin", "contact.github",
            "skills", "experience", "projects", "education")

PROMPT = """Extract a profile from the RESUME below as JSON. Use ONLY text that appears in the resume.
If something is not present, use "" or []. Never invent links, emails, dates, grades or skills.
Schema: {"name":"","headline":"","summary":"","location":"",
"contact":{"email":"","linkedin":"","github":"","portfolio":""},
"skills":{"languages":[],"frameworks_and_libraries":[],"tools_and_platforms":[],"databases":[],"other":[]},
"experience":[{"company":"","title":"","location":"","start":"YYYY-MM","end":"YYYY-MM or Present","highlights":[]}],
"projects":[{"name":"","description":"","technologies":[],"link":"","highlights":[]}],
"education":[{"institution":"","degree":"","field":"","start":"","end":"","grade":""}],
"certifications":[],"achievements":[]}
Return only the JSON object.

RESUME:
"""


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+#.]+", " ", s.lower()).strip()


def in_text(term: str, text_norm: str) -> bool:
    t = _norm(term)
    return bool(t) and f" {t} " in f" {text_norm} "


def ground_draft(draft: dict, resume_text: str) -> tuple[dict, list[str]]:
    """Drop anything the resume text does not contain. Returns (clean draft, list of dropped items)."""
    text_norm = _norm(resume_text)
    raw_text = resume_text.lower()
    dropped: list[str] = []
    out = json.loads(json.dumps(draft))  # deep copy

    for key in ("email", "linkedin", "github", "portfolio"):
        v = (out.get("contact") or {}).get(key, "")
        if v and v.lower().replace("https://", "").replace("http://", "").rstrip("/") not in raw_text:
            out["contact"][key] = ""
            dropped.append(f"contact.{key}: {v}")
    skills = out.get("skills") or {}
    for g in SKILL_GROUPS:
        keep = []
        for sk in skills.get(g, []) or []:
            (keep if in_text(sk, text_norm) else dropped).append(sk if in_text(sk, text_norm) else f"skill: {sk}")
        skills[g] = keep
    out["skills"] = skills
    for sect, field in (("experience", "company"), ("education", "institution"), ("projects", "name")):
        keep = []
        for item in out.get(sect) or []:
            if in_text(item.get(field, ""), text_norm):
                keep.append(item)
            else:
                dropped.append(f"{sect}: {item.get(field, '?')}")
        out[sect] = keep
    return out, dropped


def _get(d: dict, dotted: str):
    for part in dotted.split("."):
        d = (d or {}).get(part) if isinstance(d, dict) else None
    return d


def missing_fields(draft: dict) -> list[str]:
    out = [f for f in REQUIRED if not _get(draft, f) or (f == "skills" and not any(draft["skills"].values()))]
    out += [f"projects[{p.get('name')}].link" for p in draft.get("projects", []) if not p.get("link")]
    out += ["projects[*].live (demo URLs: only you know these)", "resume (put resume.pdf in frontend/public)",
            "personal.* (see PERSONAL_QA_TEMPLATE.md)"]
    return out


def diff_summary(current: dict, draft: dict) -> list[str]:
    lines = []
    for f in ("name", "headline", "summary", "location", "contact.email", "contact.linkedin", "contact.github"):
        a, b = _get(current, f), _get(draft, f)
        if (a or "") != (b or ""):
            lines.append(f"~ {f}: {a!r} -> {b!r}")
    for g in SKILL_GROUPS:
        cur = set(map(str.lower, (current.get("skills") or {}).get(g, [])))
        new = {s for s in (draft.get("skills") or {}).get(g, []) if s.lower() not in cur}
        gone = cur - set(map(str.lower, (draft.get("skills") or {}).get(g, [])))
        if new:
            lines.append(f"+ skills.{g}: {sorted(new)}")
        if gone:
            lines.append(f"- skills.{g} (in profile.json, not in resume): {sorted(gone)}")
    for sect, field in (("experience", "company"), ("projects", "name"), ("education", "institution")):
        cur = {x.get(field, "").lower() for x in current.get(sect, [])}
        new = {x.get(field, "") for x in draft.get(sect, []) if x.get(field, "").lower() not in cur}
        if new:
            lines.append(f"+ {sect}: {sorted(new)}")
    return lines or ["(no differences)"]


def read_resume(path: Path) -> str:
    sys.path.insert(0, str(BACKEND))
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    import documents  # noqa: PLC0415 - backend module, extracts PDF/DOCX text locally

    return documents.extract_text(path.name, path.read_bytes())


async def llm_extract(text: str) -> dict:
    sys.path.insert(0, str(BACKEND))
    from dotenv import load_dotenv  # noqa: PLC0415

    load_dotenv(BACKEND / ".env")
    import llm  # noqa: PLC0415

    raw = await llm._complete_json([{"role": "user", "content": PROMPT + text[:20000]}])  # noqa: SLF001
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("resume", type=Path, help="your resume (.pdf, .docx or .txt)")
    ap.add_argument("--from-json", type=Path, help="skip the LLM and use this extraction JSON (for testing)")
    ap.add_argument("--out", type=Path, default=DRAFT)
    args = ap.parse_args(argv)

    if args.out.resolve() == PROFILE.resolve():
        print("Refusing to write profile.json. Review the draft and copy fields over yourself.", file=sys.stderr)
        return 2
    text = read_resume(args.resume)
    if len(text.strip()) < 100:
        print("Could not read enough text (scanned PDF?). Use a text-based PDF or .docx.", file=sys.stderr)
        return 1
    draft = json.loads(args.from_json.read_text()) if args.from_json else asyncio.run(llm_extract(text))
    draft, dropped = ground_draft(draft, text)
    args.out.write_text(json.dumps(draft, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    current = json.loads(PROFILE.read_text(encoding="utf-8")) if PROFILE.exists() else {}
    print(f"Wrote {args.out} (profile.json untouched)\n\nDifferences vs profile.json:")
    print("\n".join("  " + x for x in diff_summary(current, draft)))
    if dropped:
        print("\nDropped because not found in the resume text:")
        print("\n".join("  " + x for x in dropped))
    print("\nStill missing / only you can fill:")
    print("\n".join("  - " + x for x in missing_fields(draft)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
