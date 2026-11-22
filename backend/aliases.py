"""Vocabulary normalisation for job-description matching (loader for data/aliases.json).

Recruiters say "YOE", "professional experience", "RDBMS", "front-end", "K8s"...
data/aliases.json (editable by the owner, loaded once and cached) maps those variants to one
canonical form. It is used in three places:

* the JD prompt receives a glossary, so the model reads synonyms the same way;
* requirements_norm.py normalises BOTH the profile text and the model's evidence before the
  grounding check, so a correct paraphrase is not mistaken for an invention;
* the same table is applied to `not_experienced`, so "K8s" is denied when "Kubernetes" is.

Only genuine equivalences / "is a kind of" relations belong in `skills`. Do NOT add things that
merely sit near each other (Git is not CI/CD, React is not Angular, Java is not JavaScript).

Public API kept from the first version: ALIASES, canon(), glossary_for_prompt().
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path(__file__).parent / "data" / "aliases.json"


@lru_cache(maxsize=1)
def load_aliases() -> dict[str, Any]:
    path = Path(os.getenv("ALIASES_PATH") or DEFAULT_PATH)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:  # fail loud at startup instead of silently matching nothing
        raise RuntimeError(f"Cannot load alias table {path}: {exc}") from exc
    for key in ("skills", "degree", "experience"):
        if not isinstance(data.get(key), dict):
            raise RuntimeError(f"{path}: missing section '{key}'")
    return data


def _rx(variant: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9+#.])" + re.escape(variant) + r"(?![a-z0-9+#])")


@lru_cache(maxsize=1)
def _patterns() -> tuple[tuple[re.Pattern[str], str], ...]:
    skills = load_aliases()["skills"]
    pairs = [(_rx(v), c, len(v)) for c, variants in skills.items() for v in variants]
    pairs.sort(key=lambda t: -t[2])  # longest variant first so "node.js" wins over "node"
    return tuple((rx, c) for rx, c, _ in pairs)


class _Skills:
    """dict-like view kept for backwards compatibility (`aliases.ALIASES`)."""

    def __getattr__(self, name: str):  # pragma: no cover - trivial delegation
        return getattr(load_aliases()["skills"], name)

    def __iter__(self):
        return iter(load_aliases()["skills"])

    def items(self):
        return load_aliases()["skills"].items()

    def __getitem__(self, k):
        return load_aliases()["skills"][k]


ALIASES = _Skills()


def canon(text: str) -> str:
    """Lower-case `text` and APPEND the canonical form of every variant it contains (original words kept)."""
    low = text.lower()
    extra = [c for rx, c in _patterns() if rx.search(low)]
    return low + " " + " ".join(dict.fromkeys(extra)) if extra else low


def replace_canon(text: str) -> str:
    """Lower-case `text` and REPLACE every variant with its canonical form ("k8s" -> "kubernetes")."""
    low = text.lower()
    for rx, c in _patterns():
        low = rx.sub(c, low)
    return low


def glossary_for_prompt() -> str:
    """Compact one-line-per-concept list the model should treat as equivalent."""
    d = load_aliases()
    lines = [f"- {c}: " + ", ".join(v) for c, v in d["skills"].items() if v]
    deg, exp = d["degree"], d["experience"]
    lines.append("- degree levels: bachelor = " + ", ".join(deg["levels"]["bachelor"][:10]) + "; master = " + ", ".join(deg["levels"]["master"][:7]) + "; doctorate = " + ", ".join(deg["levels"]["doctorate"][:3]))
    lines.append("- computing degree fields: " + ", ".join(deg["computing_phrases"][:9]) + ", CS, CSE, IT; 'computer-related / related technical field / STEM' also accept these")
    lines.append("- 'any graduate / any discipline / any engineering graduate' = no field restriction")
    lines.append("- entry-level wording: " + ", ".join(exp["fresher"][:10]) + " (all mean: little or no professional experience required)")
    return "\n".join(lines)
