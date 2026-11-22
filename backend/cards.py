"""Resolves project names mentioned by the model to project cards built ONLY from profile.json.

The model may reference a project by name (in a `[[cards: ...]]` marker). It never supplies a
description, technology or URL: those are copied from the profile here, so a card can not contain
anything the owner did not write. Unknown names are dropped silently.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from prompts import load_profile

FUZZY_MIN = 0.86      # conservative: "AI Career Mentor Marketplace" ~ "AI Career Mentor" passes, unrelated names do not
FUZZY_MARGIN = 0.05   # the best match must beat the runner-up by this much, otherwise it is ambiguous -> dropped
MAX_HIGHLIGHTS = 3
_SAFE_URL = re.compile(r"^https?://[^\s<>\"']+$", re.IGNORECASE)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def safe_url(value: Any) -> str:
    """Only plain http(s) URLs from the profile are ever turned into buttons."""
    v = str(value or "").strip()
    return v if _SAFE_URL.match(v) else ""


def project_card(p: dict[str, Any]) -> dict[str, Any]:
    links = {k: u for k, u in (("github", safe_url(p.get("link"))), ("live", safe_url(p.get("live")))) if u}
    return {
        "name": p.get("name", ""),
        "description": p.get("description", ""),
        "technologies": [t for t in (p.get("technologies") or []) if isinstance(t, str)],
        "highlights": [h for h in (p.get("highlights") or []) if isinstance(h, str)][:MAX_HIGHLIGHTS],
        "links": links,
    }


def all_project_cards() -> list[dict[str, Any]]:
    return [project_card(p) for p in load_profile().get("projects", []) if p.get("name")]


def _match(name: str, projects: list[dict[str, Any]]) -> dict[str, Any] | None:
    target = _norm(name)
    if not target:
        return None
    for p in projects:  # 1) exact, case/punctuation-insensitive
        if _norm(p["name"]) == target:
            return p
    scored = sorted(((SequenceMatcher(None, target, _norm(p["name"])).ratio(), p) for p in projects), key=lambda x: -x[0])
    if scored and scored[0][0] >= FUZZY_MIN and (len(scored) == 1 or scored[0][0] - scored[1][0] >= FUZZY_MARGIN):
        return scored[0][1]  # 2) conservative fuzzy
    return None


def resolve_cards(names: list[str], limit: int = 3) -> list[dict[str, Any]]:
    projects = [p for p in load_profile().get("projects", []) if p.get("name")]
    out, seen = [], set()
    for n in names:
        p = _match(n, projects)
        if p and p["name"] not in seen:
            seen.add(p["name"])
            out.append(project_card(p))
        if len(out) >= limit:
            break
    return out


_PROJECT_INTENT = re.compile(
    r"\b(projects?|built|build|builds|made|created|portfolio|github|demo|apps?|applications?|websites?|"
    r"work samples?|side projects?|repos?|repositories|showcase)\b", re.I)


_GENERIC = {"website", "system", "project", "app", "application", "management", "initiative"}
_NOT_A_NAME = {"education", "management", "preservation", "initiative", "dashboard", "summarizer", "heritage", "quality", "rental"}


def wanted(question: str) -> bool:
    """Project cards only appear when the recruiter asked about projects / what was built, or named a project."""
    q = question or ""
    if _PROJECT_INTENT.search(q):
        return True
    nq = _norm(q)
    squashed = nq.replace(" ", "")
    projects = [p for p in load_profile().get("projects", []) if p.get("name")]
    for p in projects:
        name = _norm(re.sub(r"\(.*?\)", " ", p["name"]))
        core = " ".join(w for w in name.split() if w not in _GENERIC)
        for cand in {name, core}:
            if len(cand) >= 6 and (f" {cand} " in f" {nq} " or cand.replace(" ", "") in squashed):
                return True
    counts: dict[str, int] = {}
    for p in projects:
        for w in set(_norm(p["name"]).split()):
            counts[w] = counts.get(w, 0) + 1
    return any(len(w) >= 8 and counts.get(w) == 1 and w not in _NOT_A_NAME and w in nq.split() for w in counts)
