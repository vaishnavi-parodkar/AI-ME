"""Pydantic v2 request/response models.

Every size limit lives here (or in config via env) so that oversized input is
rejected *before* it reaches the LLM.
"""
from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_USER_MESSAGE_CHARS = int(os.getenv("MAX_USER_MESSAGE_CHARS", "1000"))
MAX_ASSISTANT_HISTORY_CHARS = 8000  # assistant turns are long; clipped again in llm.py
MAX_HISTORY_MESSAGES = 200  # accepted from the client; trimmed to 20 server-side
MAX_TOTAL_CHARS = 120_000
MAX_JD_CHARS = int(os.getenv("MAX_JD_CHARS", "8000"))
MIN_JD_CHARS = 30


class ChatMessage(BaseModel):
    # Only user/assistant roles are accepted: a client can never inject a
    # "system" message.
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _strip_and_limit(cls, v: str) -> str:
        v = v.replace("\x00", "").strip()
        if not v:
            raise ValueError("Message is empty.")
        return v

    @model_validator(mode="after")
    def _role_limits(self) -> "ChatMessage":
        limit = MAX_USER_MESSAGE_CHARS if self.role == "user" else MAX_ASSISTANT_HISTORY_CHARS
        if len(self.content) > limit:
            raise ValueError(f"A {self.role} message may be at most {limit} characters.")
        return self


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_HISTORY_MESSAGES)

    @model_validator(mode="after")
    def _check(self) -> "ChatRequest":
        if self.messages[-1].role != "user":
            raise ValueError("The last message must come from the user.")
        if sum(len(m.content) for m in self.messages) > MAX_TOTAL_CHARS:
            raise ValueError("Conversation is too long. Please clear the chat and start again.")
        return self


class JDMatchRequest(BaseModel):
    job_description: str = Field(min_length=MIN_JD_CHARS, max_length=MAX_JD_CHARS)

    @field_validator("job_description")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = v.replace("\x00", "").strip()
        if len(v) < MIN_JD_CHARS:
            raise ValueError(f"Job description must be at least {MIN_JD_CHARS} characters.")
        return v


def _clean_list(items: list[str], max_items: int = 15, max_len: int = 200) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        s = str(it).strip()[:max_len]
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out[:max_items]


class JDRequirement(BaseModel):
    """One requirement from the job description, classified against the profile."""

    requirement: str = Field(min_length=2)  # canonical label (the server rewrites it for degree/experience/eligibility)
    priority: Literal["must", "nice"] = "must"
    status: Literal["met", "partial", "missing"]
    evidence: str = ""  # met/partial: what in the profile shows it; missing: closest related item (optional)
    category: Literal["skill", "degree", "experience", "eligibility", "other"] = "skill"
    original: str = ""  # the recruiter's own wording, e.g. "YOE 0-2" (max 80 chars)

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        v = str(v or "skill").strip().lower()
        return v if v in ("skill", "degree", "experience", "eligibility", "other") else "other"

    @field_validator("requirement", "evidence")
    @classmethod
    def _trim(cls, v: str) -> str:
        return str(v).strip()[:400]

    @field_validator("original")
    @classmethod
    def _trim_original(cls, v: str) -> str:
        return str(v or "").strip()[:80]


class JDLLMOutput(BaseModel):
    """What the model must return. Note: no score - the server computes it."""

    job_title: str = ""
    requirements: list[JDRequirement] = Field(min_length=1, max_length=20)
    strengths: list[str]
    gaps: list[str]
    recommendation: str = Field(min_length=1, max_length=600)
    summary: str = Field(min_length=1, max_length=1500)
    interview_questions: list[str] = []  # recruiter-voice questions that probe gaps/strengths; never answers

    @field_validator("strengths", "gaps")
    @classmethod
    def _tidy(cls, v: list[str]) -> list[str]:
        return _clean_list(v, max_items=6, max_len=300)

    @field_validator("interview_questions", mode="before")
    @classmethod
    def _tidy_questions(cls, v):
        return _clean_list(v if isinstance(v, list) else [], max_items=5, max_len=300)


_WEIGHT = {"must": 3, "nice": 1}
_CREDIT = {"met": 1.0, "partial": 0.5, "missing": 0.0}


def _verdict(score: int) -> str:
    return "Strong fit" if score >= 75 else "Partial fit" if score >= 55 else "Stretch" if score >= 35 else "Not a fit"


class JDMatchResult(BaseModel):
    """API response. Score, verdict and the skill buckets are all derived from `requirements`."""

    match_score: int = Field(ge=0, le=100)
    verdict: str
    job_title: str = ""
    must_met: int = 0
    must_total: int = 0
    requirements: list[JDRequirement]
    matching_skills: list[str]
    partial_skills: list[str]
    missing_skills: list[str]
    strengths: list[str]
    gaps: list[str]
    recommendation: str
    summary: str
    interview_questions: list[str] = []

    @classmethod
    def from_requirements(cls, reqs: list[JDRequirement], out: JDLLMOutput) -> "JDMatchResult":
        total = sum(_WEIGHT[r.priority] for r in reqs) or 1
        got = sum(_WEIGHT[r.priority] * _CREDIT[r.status] for r in reqs)
        score = round(100 * got / total)
        musts = [r for r in reqs if r.priority == "must"]
        return cls(
            match_score=score,
            verdict=_verdict(score),
            job_title=out.job_title.strip()[:120],
            must_met=sum(r.status == "met" for r in musts),
            must_total=len(musts),
            requirements=reqs,
            matching_skills=[r.requirement for r in reqs if r.status == "met"],
            partial_skills=[r.requirement for r in reqs if r.status == "partial"],
            missing_skills=[r.requirement for r in reqs if r.status == "missing"],
            strengths=out.strengths,
            gaps=out.gaps,
            recommendation=out.recommendation,
            summary=out.summary,
            interview_questions=out.interview_questions,  # display only: never feeds the score
        )


class QuestionCategory(BaseModel):
    title: str
    questions: list[str]


class ProfileFact(BaseModel):
    label: str
    value: str


class ProjectCardModel(BaseModel):
    """A project as shown in the UI. Built only from profile.json (see cards.py)."""

    name: str
    description: str = ""
    technologies: list[str] = []
    highlights: list[str] = []
    links: dict[str, str] = {}  # keys: github, live (only present when the profile has a safe http(s) URL)


class QuickAction(BaseModel):
    label: str
    prompt: str


class PublicExperience(BaseModel):
    company: str = ""
    title: str = ""
    location: str = ""
    start: str = ""
    end: str = ""
    highlights: list[str] = []


class PublicProfile(BaseModel):
    name: str = ""
    summary: str = ""
    experience: list[PublicExperience] = []
    skills: dict[str, list[str]] = {}
    headline: str = ""
    links: dict[str, str] = {}
    suggested_questions: list[str] = []
    categories: list[QuestionCategory] = []
    facts: list[ProfileFact] = []
    top_skills: list[str] = []
    projects: list[ProjectCardModel] = []
    has_resume: bool = False  # profile.json "resume" is set; the UI additionally probes that the file is really a PDF
    resume_url: str = ""
    quick_actions: list[QuickAction] = []


class FeedbackRequest(BaseModel):
    """Anonymous thumbs up/down. Deliberately carries no message text."""

    rating: Literal["up", "down"]


class ErrorResponse(BaseModel):
    error: str
