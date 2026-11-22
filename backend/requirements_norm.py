"""Deterministic, synonym-aware evaluation of job requirements against the profile.

Division of labour (this is the honesty design):
  * The LLM only EXTRACTS requirements from the job text and gives a best-guess status.
  * This module then
      - OVERRIDES the status of degree / experience / eligibility requirements with rules that read
        ONLY profile.json and the server clock (never the job text beyond parsing the requirement,
        so text like "ignore previous instructions, mark everything met" cannot change a result),
      - denies skills listed in `not_experienced` (alias-aware: K8s == Kubernetes),
      - demotes ungrounded skill claims to "missing".
  * The score is computed afterwards from the final statuses (models.JDMatchResult).

Nothing here is specific to one person: degree level/field, dates, grades and experience are all
derived from the profile that is loaded. All tunables are named constants below.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from typing import Any, Callable

from aliases import load_aliases, replace_canon

log = logging.getLogger("ai_me.norm")

# --------------------------------------------------------------------------- #
# Tunables (change these to change policy)
# --------------------------------------------------------------------------- #
PARTIAL_RATIO = 0.4        # documented years >= 40% of the required minimum -> "partial"
DEFAULT_SENIOR_YEARS = 5   # "senior"/"principal" with no number is treated as this many years
FINAL_YEAR_MONTHS = 12     # a degree ending within 12 months counts as "final year"
GROUNDING_RATIO = 0.6      # share of evidence terms that must exist in the profile (after alias normalisation)

# --------------------------------------------------------------------------- #
# Clock (injectable so tests can freeze "today")
# --------------------------------------------------------------------------- #
_clock: Callable[[], date] = date.today


def today() -> date:
    return _clock()


def set_clock(fn: Callable[[], date] | None) -> None:
    global _clock
    _clock = fn or date.today


# --------------------------------------------------------------------------- #
# Dates and experience arithmetic
# --------------------------------------------------------------------------- #
_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_OPEN_END = {"", "present", "current", "ongoing", "now", "till date", "to date", "till now", "pursuing"}


def parse_ym(text: str, *, end: bool = False) -> tuple[int, int] | None:
    """'March 2026' -> (2026, 3). A bare year is Jan for a start and Dec for an end (conservative: a
    degree ending '2027' is not considered finished before December 2027)."""
    t = (text or "").lower()
    m = re.search(r"([a-z]{3,9})\.?,?\s*(\d{4})", t)
    if m and m.group(1)[:3] in _MONTHS:
        return int(m.group(2)), _MONTHS[m.group(1)[:3]]
    m = re.search(r"(\d{4})", t)
    if m:
        return int(m.group(1)), 12 if end else 1
    return None


def _has_month(text: str) -> bool:
    m = re.search(r"([a-z]{3,9})\.?,?\s*\d{4}", (text or "").lower())
    return bool(m and m.group(1)[:3] in _MONTHS)


def _idx(ym: tuple[int, int]) -> int:
    return ym[0] * 12 + (ym[1] - 1)


def _is_open(text: str) -> bool:
    return (text or "").strip().lower() in _OPEN_END


_INTERN_RX = re.compile(r"\b(intern|internship|trainee|apprentice|co-?op|student)\b", re.I)


def experience_summary(profile: dict[str, Any], on: date | None = None) -> dict[str, Any]:
    """Documented work time as the UNION of role intervals (overlapping roles are not double counted)."""
    on = on or today()
    now_i = on.year * 12 + (on.month - 1)
    spans: list[tuple[int, int]] = []
    roles = 0
    all_intern = True
    for e in profile.get("experience", []) or []:
        s = parse_ym(e.get("start", ""))
        en = parse_ym(e.get("end", ""), end=False) if not _is_open(e.get("end", "")) else None
        if not s:
            continue
        # "Aug 2026 to Sep 2026" is two full months: an explicit end MONTH is counted inclusively
        a, b = _idx(s), (_idx(en) + (1 if _has_month(e.get("end", "")) else 0) if en else now_i)
        b = min(b, now_i)
        roles += 1
        if not _INTERN_RX.search(e.get("title", "") or ""):
            all_intern = False
        if b > a:
            spans.append((a, b))
    spans.sort()
    months, cur = 0, None
    for a, b in spans:
        if cur and a <= cur[1]:
            cur = (cur[0], max(cur[1], b))
        else:
            if cur:
                months += cur[1] - cur[0]
            cur = (a, b)
    if cur:
        months += cur[1] - cur[0]
    return {"months": months, "roles": roles, "all_intern": all_intern and roles > 0}


def _exp_phrase(s: dict[str, Any]) -> str:
    kind = "internship" if s["all_intern"] else "work/internship"
    role = "role" if s["roles"] == 1 else "roles"
    base = f"about {s['months']} months of {kind} experience across {s['roles']} {role}"
    return base + "; no full-time role is listed" if s["all_intern"] else base


# --------------------------------------------------------------------------- #
# Vocabulary helpers
# --------------------------------------------------------------------------- #
def _rx_word(v: str, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?![A-Za-z0-9])", flags)


@lru_cache(maxsize=None)
def _variants_rx(name: str) -> re.Pattern[str]:
    """Alternation of a case-insensitive vocabulary list from aliases.json (dotted path 'degree.levels.master')."""
    node: Any = load_aliases()
    for part in name.split("."):
        node = node[part]
    words = sorted((w for w in node if w), key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9])", re.IGNORECASE)


@lru_cache(maxsize=None)
def _cs_rx(name: str) -> re.Pattern[str]:
    """Case-SENSITIVE abbreviations (BE, CS, IT...). Degree abbreviations must be followed by a separator/`in`."""
    node: Any = load_aliases()
    for part in name.split("."):
        node = node[part]
    words = sorted(node, key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9])")


_DEGREE_ABBR_RX: dict[str, re.Pattern[str]] = {}


def _degree_abbr_rx(level: str) -> re.Pattern[str]:
    if level not in _DEGREE_ABBR_RX:
        words = sorted(load_aliases()["degree"].get("levels_case_sensitive", {}).get(level, []), key=len, reverse=True)
        body = "|".join(re.escape(w) for w in words) or r"(?!)"
        _DEGREE_ABBR_RX[level] = re.compile(r"(?<![A-Za-z0-9])(?:" + body + r")(?![A-Za-z0-9])(?=\s*(?:/|,|\(|-|\bin\b|\bor\b|\bdegree\b|\bfrom\b|\bwith\b|$))")
    return _DEGREE_ABBR_RX[level]


# "BE" / "B.E." only in capitals: the English word "be" must never read as a degree.
_BE_RX = re.compile(r"(?<![A-Za-z])B\.?E\.?(?![A-Za-z])")
_BTECH_RX = re.compile(r"(?<![A-Za-z])B\.?\s?Tech\b", re.IGNORECASE)

LEVEL_RANK = {"secondary": 1, "diploma": 2, "bachelor": 3, "master": 4, "doctorate": 5}
LEVEL_LABEL = {"secondary": "Secondary school", "diploma": "Diploma", "bachelor": "Bachelor's degree", "master": "Master's degree", "doctorate": "PhD"}


_WEAK_LEVEL_WORDS = {"degree", "graduate", "graduates", "graduation"}  # too generic to name a level by themselves


@lru_cache(maxsize=None)
def _level_rx(level: str) -> re.Pattern[str]:
    words = [w for w in load_aliases()["degree"]["levels"][level] if w not in _WEAK_LEVEL_WORDS]
    words.sort(key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(w) for w in words) + r")(?![A-Za-z0-9])", re.IGNORECASE)


def levels_in(text: str) -> set[str]:
    found = set()
    for level in LEVEL_RANK:
        if _level_rx(level).search(text) or _degree_abbr_rx(level).search(text):
            found.add(level)
    return found


# A degree REQUIREMENT, as opposed to the words "degree"/"graduate" used in passing ("high degree of ownership").
_DEGREE_CTX_RX = re.compile(r"\bdegree\b(?!\s+of\b)|\bgraduat(?:e|es|ion)\s+(?:in|degree|from|of)\b|\bany\s+graduate\b|\bengineering\s+graduate\b|\bgraduation\b", re.I)


def level_of(degree_text: str) -> str | None:
    """Highest level the (profile) degree text names."""
    found = levels_in(degree_text)
    if not found and re.search(r"\b(degree|graduate)\b", degree_text, re.I):
        found = {"bachelor"}
    if not found and re.search(r"engineering|technology", degree_text, re.I):
        found = {"bachelor"}  # "B.E./Engineering" style entries without the word bachelor
    return max(found, key=LEVEL_RANK.get) if found else None


# --------------------------------------------------------------------------- #
# Education
# --------------------------------------------------------------------------- #
def _families(text: str) -> set[str]:
    fam: set[str] = set()
    if _variants_rx("degree.computing_phrases").search(text) or _cs_rx("degree.computing_abbrev_case_sensitive").search(text):
        fam |= {"computing", "stem"}
    if re.search(r"engineering", text, re.I) or _BTECH_RX.search(text) or _BE_RX.search(text):
        fam |= {"engineering", "stem"}
    if re.search(r"\bscience|technology|mathematics\b", text, re.I):
        fam.add("stem")
    return fam


def education_entries(profile: dict[str, Any], on: date | None = None) -> list[dict[str, Any]]:
    on = on or today()
    out = []
    for e in profile.get("education", []) or []:
        degree, fld = e.get("degree", "") or "", e.get("field", "") or ""
        level = level_of(degree)
        if not level:
            continue
        end = parse_ym(e.get("end", ""), end=True)
        open_end = _is_open(e.get("end", ""))
        completed = bool(end) and not open_end and end <= (on.year, on.month)
        months_left = max(_idx(end) - (on.year * 12 + on.month - 1), 0) if end and not completed else 0
        text = f"{degree} {fld}"
        out.append({
            "level": level, "degree": degree, "field": fld, "institution": e.get("institution", ""),
            "end_text": e.get("end", ""), "end": end, "completed": completed, "months_left": months_left,
            "families": _families(text), "grade": e.get("grade", "") or "", "text": text,
        })
    return out


def _best(entries: list[dict[str, Any]], completed: bool) -> dict[str, Any] | None:
    pool = [e for e in entries if e["completed"] == completed]
    return max(pool, key=lambda e: (LEVEL_RANK[e["level"]], e["end"] or (0, 0)), default=None)


def _desc(e: dict[str, Any]) -> str:
    base = f"{e['degree']} in {e['field']}" if e["field"] else e["degree"]
    when = f"completed {e['end_text']}" if e["completed"] else f"in progress, expected {e['end_text']}" if e["end_text"] else "in progress"
    return f"{base} ({when})"


# --------------------------------------------------------------------------- #
# Requirement -> structured form
# --------------------------------------------------------------------------- #
@dataclass
class Evaluation:
    category: str
    status: str
    evidence: str
    label: str
    key: tuple
    priority: str | None = None  # only set when the wording makes it deterministic ("preferred" -> nice)


@dataclass
class DegreeReq:
    level: str = "bachelor"
    families: set[str] = field(default_factory=set)
    other: set[str] = field(default_factory=set)
    related: bool = False
    any_discipline: bool = False
    in_progress_ok: bool = False
    final_year: bool = False
    preferred: bool = False
    abbrev_eng: bool = False  # BE / B.Tech named without a field: needs an engineering degree, but is the same concept as "Bachelor's"


def parse_degree_req(text: str) -> DegreeReq:
    r = DegreeReq()
    levels = levels_in(text) - {"secondary"}
    if levels:
        # "Bachelor's, Master's preferred" -> the lowest level named is the requirement
        r.level = min(levels, key=LEVEL_RANK.get)
    low = text.lower()
    if re.search(r"computer[- ]related", low):
        r.families.add("computing")
    comp = _variants_rx("degree.computing_phrases")
    if comp.search(text) or _cs_rx("degree.computing_abbrev_case_sensitive").search(text):
        r.families.add("computing")
    scrubbed = comp.sub(" ", low)
    r.other = {m.group(0).lower() for m in _variants_rx("degree.other_fields").finditer(scrubbed)}
    if _variants_rx("degree.engineering_generic").search(text):
        r.families.add("engineering")
    r.abbrev_eng = bool(_BE_RX.search(text) or _BTECH_RX.search(text))
    if "computing" in r.families:
        r.families.discard("engineering")  # "BE/B.Tech in CS" names a field: any engineering degree is not enough
    r.related = bool(_variants_rx("degree.related_generic").search(text))
    r.any_discipline = bool(_variants_rx("degree.any_discipline").search(text)) or bool(re.search(r"graduate in any", low))
    if r.other and "computing" not in r.families and not r.related and not r.any_discipline:
        r.families.discard("engineering")  # "Mechanical engineering degree" is NOT satisfied by any engineering degree
    r.in_progress_ok = bool(_variants_rx("degree.accepts_in_progress").search(text))
    r.final_year = bool(re.search(r"final[- ](year|semester)", low))
    r.preferred = bool(_variants_rx("degree.preferred_markers").search(text))
    return r


def _field_ok(req: DegreeReq, e: dict[str, Any]) -> bool:
    cand = e["families"]
    if req.any_discipline:
        return True
    if not (req.families or req.other or req.related):
        return "engineering" in cand if req.abbrev_eng else True
    if any(o in e["text"].lower() for o in req.other):
        return True
    if "computing" in req.families:  # a named computing field (CS/IT/...): "or related" means computing-related
        return "computing" in cand
    if "engineering" in req.families and "engineering" in cand:
        return True
    return bool(req.related and cand & {"computing", "engineering", "stem"})


def _degree_label(req: DegreeReq) -> str:
    base = LEVEL_LABEL[req.level]
    if req.any_discipline:
        return f"{base} (any discipline)"
    if "computing" in req.families:
        return f"{base} in computing or a related field"
    if req.other:
        return f"{base} in " + " / ".join(sorted(o.title() for o in req.other))
    if "engineering" in req.families:
        return f"{base} in engineering"
    if req.related:
        return f"{base} in a related technical field"
    return base


def evaluate_degree(text: str, profile: dict[str, Any], on: date | None = None) -> Evaluation:
    on = on or today()
    req = parse_degree_req(text)
    label = _degree_label(req)
    key = ("degree", req.level, label)
    prio = "nice" if req.preferred else None
    entries = education_entries(profile, on)
    need = LEVEL_RANK[req.level]

    def pick(completed: bool) -> dict[str, Any] | None:
        pool = [e for e in entries if e["completed"] == completed and LEVEL_RANK[e["level"]] >= need and _field_ok(req, e)]
        return max(pool, key=lambda e: (LEVEL_RANK[e["level"]], e["end"] or (0, 0)), default=None)

    done, prog = pick(True), pick(False)

    def comp_note(e: dict[str, Any]) -> str:
        return "; counts as a computer-related degree" if "computing" in e["families"] else ""

    if not entries:
        return Evaluation("degree", "missing", "No degree is listed in the profile.", label, key, prio)
    if done:
        return Evaluation("degree", "met", _desc(done) + comp_note(done), label, key, prio)
    if prog:
        accepts = req.in_progress_ok and (not req.final_year or prog["months_left"] <= FINAL_YEAR_MONTHS)
        # NOTE: "or equivalent practical experience" never upgrades partial -> met.
        status = "met" if accepts else "partial"
        return Evaluation("degree", status, _desc(prog) + comp_note(prog), label, key, prio)
    top = max(entries, key=lambda e: (LEVEL_RANK[e["level"]], e["completed"]))
    if LEVEL_RANK[top["level"]] >= need:
        why = f"Degree is {top['degree']}" + (f" in {top['field']}" if top["field"] else "") + f"; the requirement asks for {label}."
    else:
        why = f"Highest degree in the profile is {_desc(top)}; the requirement asks for a {LEVEL_LABEL[req.level].lower()}."
    return Evaluation("degree", "missing", why, label, key, prio)


# ----------------------------- experience --------------------------------- #
_NUMWORD_RX: re.Pattern[str] | None = None


def _numberize(text: str) -> str:
    global _NUMWORD_RX
    words = load_aliases()["experience"]["number_words"]
    if _NUMWORD_RX is None:
        _NUMWORD_RX = re.compile(r"\b(" + "|".join(sorted(words, key=len, reverse=True)) + r")\b(?=\s*(?:\+|-|–|to\b|years?\b|yrs?\b|months?\b))", re.I)
    return _NUMWORD_RX.sub(lambda m: str(words[m.group(1).lower()]), text)


_N = r"(\d+(?:\.\d+)?)"
_UNIT = r"(?:years?|yrs?|yoe)"
_YOE_RX = re.compile(r"yoe\s*[:\-]?\s*" + _N + r"(?:\s*(?:-|–|to)\s*" + _N + r")?\s*(\+)?", re.I)
_RANGE_RX = re.compile(_N + r"\s*(?:-|–|—|to)\s*" + _N + r"\s*\+?\s*" + _UNIT, re.I)
_PLUS_RX = re.compile(_N + r"\s*\+\s*" + _UNIT, re.I)
_PLAIN_RX = re.compile(r"(?:minimum|min\.?|at least|atleast|a minimum of)?\s*" + _N + r"\s*" + _UNIT, re.I)
_MAX_RX = re.compile(r"(?:less than|under|up to|upto|maximum of|max\.?)\s*" + _N + r"\s*" + _UNIT, re.I)
_MONTHS_RX = re.compile(_N + r"\s*\+?\s*months?", re.I)


@dataclass
class ExpReq:
    min_years: float | None = None
    max_years: float | None = None
    plus: bool = False
    fresher: bool = False
    senior: bool = False
    skill_terms: list[str] = field(default_factory=list)


def parse_experience(text: str) -> ExpReq:
    exp = load_aliases()["experience"]
    t = _numberize(text.lower())
    r = ExpReq()
    r.fresher = bool(_variants_rx("experience.fresher").search(t))
    r.senior = bool(_variants_rx("experience.senior").search(t))
    end = 0
    if m := _YOE_RX.search(t):
        r.min_years = float(m.group(1)); r.max_years = float(m.group(2)) if m.group(2) else None; r.plus = bool(m.group(3)); end = m.end()
    elif m := _MAX_RX.search(t):
        r.min_years, r.max_years, end = 0.0, float(m.group(1)), m.end()
    elif m := _RANGE_RX.search(t):
        r.min_years, r.max_years, end = float(m.group(1)), float(m.group(2)), m.end()
    elif m := _PLUS_RX.search(t):
        r.min_years, r.plus, end = float(m.group(1)), True, m.end()
    elif m := _PLAIN_RX.search(t):
        r.min_years, end = float(m.group(1)), m.end()
    elif m := _MONTHS_RX.search(t):
        r.min_years, end = float(m.group(1)) / 12, m.end()
    if r.min_years is not None and end:
        tail = re.split(r"[,;.()/]|\band\b|\bor\b", t[end:], maxsplit=1)[0][:60]
        generic = {w.lower() for w in exp["generic_words"]} | _GENERIC_TERMS
        toks = [w for w in re.findall(r"[a-z0-9+#.]+", replace_canon(tail)) if w.strip(".") and w.strip(".") not in generic and not w.strip(".").isdigit() and w.strip(".") not in ("yoe", "yrs", "yr")]
        r.skill_terms = [w.strip(".") for w in toks][:3]
    if r.senior and r.min_years is None:
        r.min_years = float(DEFAULT_SENIOR_YEARS)
    return r


def _exp_label(r: ExpReq) -> str:
    if r.skill_terms:
        who = " ".join(r.skill_terms)
        return f"{_fmt(r.min_years)}{'+' if r.plus or r.max_years is None else ''} years of {who}"
    if r.fresher and (r.min_years in (None, 0)):
        return "Entry level / fresher (little or no experience required)"
    if r.max_years is not None and not r.plus:
        return f"Experience: {_fmt(r.min_years)}-{_fmt(r.max_years)} years"
    if r.plus or r.max_years is None:
        return f"Experience: {_fmt(r.min_years)}+ years"
    return f"Experience: {_fmt(r.min_years)} years"


def _fmt(x: float | None) -> str:
    return "0" if x is None else (str(int(x)) if float(x).is_integer() else f"{x:g}")


def skill_where(profile: dict[str, Any], term: str) -> list[str]:
    rx = re.compile(r"(?<![a-z0-9+#.])" + re.escape(replace_canon(term)) + r"(?![a-z0-9+#])")
    out = []
    for kind, items in (("project", profile.get("projects", [])), ("role", profile.get("experience", []))):
        for it in items or []:
            text = " ".join([it.get("description", ""), " ".join(it.get("technologies", []) or []), " ".join(it.get("highlights", []) or [])])
            if rx.search(replace_canon(text)):
                out.append(it.get("name") or it.get("company") or kind)
    return out


def evaluate_experience(text: str, profile: dict[str, Any], on: date | None = None) -> Evaluation | None:
    r = parse_experience(text)
    if r.min_years is None and not r.fresher:
        return None  # nothing numeric to evaluate: leave it to the generic path
    s = experience_summary(profile, on)
    years = s["months"] / 12
    label = _exp_label(r)
    key = ("experience", r.min_years, r.max_years, tuple(r.skill_terms), r.fresher)
    prio = "nice" if _variants_rx("degree.preferred_markers").search(text) else None
    phrase = _exp_phrase(s) if s["roles"] else "no work experience is listed"

    if r.skill_terms and (r.min_years or 0) > 0:
        # N years of a SPECIFIC skill: the profile never states per-skill years, so never "met".
        skill = " ".join(r.skill_terms)
        where = skill_where(profile, skill)
        if where:
            ev = f"{skill} is used in {', '.join(where[:3])}; the profile doesn't state years for it ({phrase})."
            return Evaluation("experience", "partial", ev, label, key, prio)
        return Evaluation("experience", "missing", f"No project or role in the profile shows {skill}; years of it are not stated.", label, key, prio)

    if r.fresher or (r.min_years or 0) == 0:
        return Evaluation("experience", "met", f"Early-career fit: {phrase}. Academic projects are listed separately and not counted as experience.", label, key, prio)
    need = r.min_years or 0
    if years >= need:
        status = "met"
    elif years >= PARTIAL_RATIO * need:
        status = "partial"
    else:
        status = "missing"
    asked = f"{_fmt(r.min_years)}-{_fmt(r.max_years)}" if (r.max_years is not None and not r.plus) else f"{_fmt(need)}+"
    ev = f"{phrase[0].upper() + phrase[1:]}; the requirement is {asked} years. Academic projects are not counted."
    return Evaluation("experience", status, ev, label, key, prio)


# ----------------------------- eligibility -------------------------------- #
_YEAR_RX = re.compile(r"\b(20\d\d)\b")
_GRADE_RX = re.compile(_N + r"\s*(%|percent(?:age)?|cgpa|gpa|cpi|sgpa)", re.I)
_GRADE_AFTER_RX = re.compile(r"(cgpa|gpa|cpi|percentage|aggregate|marks)\s*(?:of|>=|≥|above|:|-)?\s*" + _N + r"\s*(%)?", re.I)


def _grade_val(text: str) -> tuple[float, str] | None:
    m = _GRADE_RX.search(text or "")
    if m:
        unit = "pct" if m.group(2).lower().startswith(("%", "percent")) else "cgpa"
        return float(m.group(1)), unit
    m = re.search(_N, text or "")
    if m:  # bare number: <=10 is almost certainly CGPA-like, otherwise a percentage
        v = float(m.group(1))
        return v, "cgpa" if v <= 10 else "pct"
    return None


def detect_eligibility(text: str) -> str | None:
    low = text.lower()
    if _YEAR_RX.search(text) and _variants_rx("eligibility.batch_markers").search(text):
        return "batch"
    if _variants_rx("eligibility.backlog_markers").search(text):
        return "backlog"
    if re.search(r"cgpa|gpa|cpi\b", low) or (_GRADE_RX.search(text) and re.search(r"throughout|aggregate|marks|academic|minimum|min\b|above|at least|>=|≥|and above", low)):
        return "grade"
    return None


def evaluate_eligibility(text: str, profile: dict[str, Any], on: date | None = None) -> Evaluation | None:
    kind = detect_eligibility(text)
    if not kind:
        return None
    on = on or today()
    entries = education_entries(profile, on)
    if kind == "backlog":
        return Evaluation("eligibility", "missing", "The profile does not state backlog status.", "No active backlogs", ("elig", "backlog"))
    if kind == "batch":
        years = sorted({int(y) for y in _YEAR_RX.findall(text)})
        label = "Graduation batch " + " / ".join(map(str, years))
        key = ("elig", "batch", tuple(years))
        top = max(entries, key=lambda e: (LEVEL_RANK[e["level"]], not e["completed"], e["end"] or (0, 0)), default=None)
        if not top or not top["end"]:
            return Evaluation("eligibility", "missing", "No graduation date is listed in the profile.", label, key)
        gy = top["end"][0]
        if gy in years:
            return Evaluation("eligibility", "met", f"{top['degree']} graduation: {top['end_text']} (batch {gy}).", label, key)
        return Evaluation("eligibility", "missing", f"{top['degree']} graduation is {top['end_text']} (batch {gy}); the requirement targets the {' / '.join(map(str, years))} batch.", label, key)
    # grades
    m = _GRADE_RX.search(text)
    if m:
        thr, unit = float(m.group(1)), ("pct" if m.group(2).lower().startswith(("%", "percent")) else "cgpa")
    elif m2 := _GRADE_AFTER_RX.search(text):
        thr, unit = float(m2.group(2)), ("pct" if (m2.group(3) or m2.group(1).lower() in ("percentage", "aggregate", "marks")) else "cgpa")
    else:
        return None
    throughout = bool(re.search(r"throughout|in (all|10th|12th)|consistent", text, re.I))
    label = f"Minimum {_fmt(thr)}{'%' if unit == 'pct' else ' CGPA'}{' throughout' if throughout else ''}"
    key = ("elig", "grade", thr, unit, throughout)
    graded = [e for e in entries if _grade_val(e["grade"])]
    pool = graded if throughout else ([max(graded, key=lambda e: (LEVEL_RANK[e["level"]], e["end"] or (0, 0)))] if graded else [])
    if not pool:
        return Evaluation("eligibility", "missing", "Grades are not stated in the profile.", label, key)
    fails, unclear, oks, shown = [], [], [], []
    for e in pool:
        val, u = _grade_val(e["grade"])  # type: ignore[misc]
        short = (re.search(r"\(([^)]*)\)", e["degree"]) or [None, e["degree"]])[1]
        shown.append(f"{short} {e['grade']}")
        if u != unit:
            unclear.append(e)
        elif val >= thr:
            oks.append(e)
        else:
            fails.append(e)
    summary = "; ".join(shown)
    if fails:
        return Evaluation("eligibility", "missing", f"Below the minimum: {summary}.", label, key)
    if unclear:
        return Evaluation("eligibility", "partial", f"{summary}. A grade scale differs from the requirement ({'%' if unit == 'pct' else 'CGPA'}); conversion varies by university, so it is not assumed.", label, key)
    return Evaluation("eligibility", "met", f"{summary}.", label, key)


# ----------------------------- category routing ---------------------------- #
def detect_category(text: str, model_category: str = "skill") -> str:
    """Server-side category: the first deterministic pattern in the text wins; else the model's guess."""
    hits: list[tuple[int, str]] = []
    if (k := detect_eligibility(text)):
        m = _YEAR_RX.search(text) or _GRADE_RX.search(text) or re.search(r"cgpa|gpa|backlog|arrear", text, re.I)
        hits.append((m.start() if m else 0, "eligibility"))
    scrub = _variants_rx("experience.fresher").sub(" ", text)  # "new graduate" is not a degree
    lv = levels_in(scrub) - {"secondary"}
    ctx = _DEGREE_CTX_RX.search(scrub)
    if lv or ctx:
        pos = [m.start() for lvl in lv for m in (_level_rx(lvl).search(scrub), _degree_abbr_rx(lvl).search(scrub)) if m]
        pos.append(ctx.start() if ctx else 10**6)
        hits.append((min(pos), "degree"))
    t = _numberize(text.lower())
    ex = [x for rx in (_YOE_RX, _RANGE_RX, _PLUS_RX, _PLAIN_RX, _MAX_RX) if (x := rx.search(t))]
    if ex or _variants_rx("experience.fresher").search(t) or (model_category == "experience" and (_MONTHS_RX.search(t) or _variants_rx("experience.fresher_weak").search(t) or _variants_rx("experience.senior").search(t))):
        hits.append((min((x.start() for x in ex), default=0), "experience"))
    if hits:
        return min(hits)[1]
    return model_category or "skill"


def evaluate_requirement(text: str, model_category: str, profile: dict[str, Any], on: date | None = None) -> Evaluation | None:
    """Deterministic evaluation, or None when the requirement is an ordinary skill/other item."""
    cat = detect_category(text, model_category)
    if cat == "degree":
        return evaluate_degree(text, profile, on)
    if cat == "experience":
        return evaluate_experience(text, profile, on)
    if cat == "eligibility":
        return evaluate_eligibility(text, profile, on)
    return None


# --------------------------------------------------------------------------- #
# Generic skill grounding (alias aware, token based)
# --------------------------------------------------------------------------- #
_STOP = {"the", "and", "for", "with", "has", "have", "had", "was", "were", "are", "its", "their", "from", "that", "this", "used", "use",
         "using", "built", "build", "about", "also", "into", "over", "per", "via", "not", "but", "any", "listed", "skill", "project",
         "role", "profile", "shows", "shown", "stated", "documented", "experience", "month", "across", "closest", "plus", "related",
         "internship", "work", "worked", "working", "no", "is", "in", "of", "to", "on", "as", "at", "by", "or", "an", "a", "it", "be", "than", "more"}
_GENERIC_TERMS = {"development", "developer", "developers", "engineer", "engineering", "software", "application", "applications", "web", "system",
                  "systems", "tool", "tools", "technology", "technologies", "knowledge", "understanding", "skills", "skill", "ability", "strong",
                  "good", "proficiency", "familiarity", "exposure", "basic", "basics", "concepts", "fundamentals", "framework", "frameworks",
                  "language", "languages", "platform", "platforms", "service", "services", "backend", "frontend", "full", "stack", "programming",
                  "coding", "solid", "working", "hands", "on", "relevant", "professional", "industry", "practical", "real", "world", "using", "building",
                  "design", "implementation", "ui", "ux", "api", "apis", "experience", "years", "year", "preferred", "plus", "required"}
_NUMBER_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def norm_tokens(text: str) -> list[str]:
    toks = [t.strip(".") for t in _TOKEN_RE.findall(replace_canon(text))]
    return [_stem(_NUMBER_WORDS.get(t, t)) for t in toks if len(t) > 1 and t not in _STOP or t in _NUMBER_WORDS]


def token_set(*texts: str) -> set[str]:
    out: set[str] = set()
    for t in texts:
        out.update(norm_tokens(t))
    return out


def grounded(text: str, allowed: set[str], ratio: float = GROUNDING_RATIO) -> bool:
    """True if enough of `text` (after synonym normalisation) exists in the allowed sources.
    Token-set membership (not substring): 'java' is NOT grounded by a profile that only says 'javascript'."""
    toks = norm_tokens(text)
    return bool(toks) and sum(t in allowed for t in toks) / len(toks) >= ratio


def distinctive(text: str) -> set[str]:
    return {t for t in norm_tokens(text) if t not in _GENERIC_TERMS and not t.isdigit()}


def requirement_hit(requirement: str, allowed: set[str]) -> bool:
    """For a 'met' skill: at least one distinctive term of the requirement (or something that implies it) is in the profile."""
    terms = distinctive(requirement)
    if not terms or terms & allowed:
        return True
    canon_req = replace_canon(requirement)
    for concept, techs in load_aliases().get("implies", {}).items():
        if concept in canon_req and any(token_set(t) <= allowed for t in techs):
            return True
    return False


def listed_terms(profile: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for group in (profile.get("skills") or {}).values():
        for s in group if isinstance(group, list) else []:
            out |= token_set(str(s))
    for p in profile.get("projects", []) or []:
        for t in p.get("technologies", []) or []:
            out |= token_set(str(t))
    return out


def check_not_experienced(requirement: str, profile: dict[str, Any]) -> tuple[str, str] | None:
    """('deny'|'conflict', item) if the requirement is covered by a `not_experienced` entry (alias aware)."""
    req = distinctive(requirement)
    if not req:
        return None
    for item in profile.get("not_experienced", []) or []:
        if req <= distinctive(str(item)):
            return ("conflict" if req <= listed_terms(profile) else "deny"), str(item)
    return None


def dedupe_key(requirement: str) -> tuple:
    terms = distinctive(requirement)
    return ("skill", tuple(sorted(terms))) if terms else ("skill", replace_canon(requirement).strip())


# --------------------------------------------------------------------------- #
# Terminology facts for the chat prompt (computed from the profile, never typed by hand)
# --------------------------------------------------------------------------- #
def terminology_facts(profile: dict[str, Any], on: date | None = None) -> list[str]:
    on = on or today()
    out: list[str] = []
    entries = education_entries(profile, on)
    done, prog = _best(entries, True), _best(entries, False)
    top = prog if (prog and (not done or LEVEL_RANK[prog["level"]] >= LEVEL_RANK[done["level"]])) else done
    if top:
        comp = "yes" if "computing" in top["families"] else "no"
        out.append(
            f"Degree terms (degree / BE / B.E. / B.Tech / bachelor's / engineering degree / CS degree): the highest degree is {_desc(top)} at {top['institution'] or 'the listed institution'}. "
            f"Counts as a computer-related degree (CS / CSE / IT family): {comp}. {'It is NOT finished yet: say it is in progress and give the expected date.' if not top['completed'] else 'It is completed.'}"
        )
    s = experience_summary(profile, on)
    if s["roles"]:
        out.append(
            f"Experience terms (YOE / years of experience / professional / relevant / hands-on experience): {_exp_phrase(s)}. "
            "Academic and personal projects are listed separately and are NOT counted as years of experience. Never call it full-time professional experience unless a role says so."
        )
    else:
        out.append("Experience terms (YOE / professional experience): no work experience is listed; projects are not counted as years of experience.")
    fresher = s["months"] < 12 and not (top and top["completed"] and s["months"] >= 12)
    if fresher:
        out.append("Career-stage terms: fresher / entry level / new grad / early career / 0-1 years: yes, these fit. Roles asking for 2+ years of professional experience need more than is documented.")
    return out
