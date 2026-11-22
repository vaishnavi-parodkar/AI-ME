"""Offline tests: marker stream filter, card resolution (grounded in profile.json), NDJSON event order."""
import json
import os
import sys
from pathlib import Path

FIX = Path(__file__).parent / "fixtures" / "sample_profile.json"
os.environ["PROFILE_PATH"] = str(FIX)
os.environ["ALLOWED_ORIGINS"] = "http://localhost:5173"
os.environ["RATE_LIMIT_PER_MINUTE"] = "5"  # same as test_plumbing: security.py reads env once at import
os.environ["DAILY_REQUEST_CAP"] = "1000"
os.environ.pop("GROQ_API_KEY", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

import cards
import llm
import main
import prompts
from followups import FollowupFilter, MarkerFilter

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def profile(monkeypatch, tmp_path):
    d = json.loads(FIX.read_text())
    d["projects"] = [
        {"name": "Demo Chat", "description": "A chat app", "technologies": ["Python", "React"], "link": "https://github.com/me/demo-chat"},
        {"name": "Career Mentor Marketplace", "description": "Marketplace", "technologies": ["Java"], "link": "https://github.com/me/cm",
         "live": "https://cm.example.app", "highlights": ["h1", "h2", "h3", "h4"]},
        {"name": "Evil Link", "description": "x", "link": "javascript:alert(1)", "live": "data:text/html,hi"},
    ]
    p = tmp_path / "p.json"
    p.write_text(json.dumps(d))
    monkeypatch.setenv("PROFILE_PATH", str(p))
    prompts.reload_profile()
    yield
    monkeypatch.setenv("PROFILE_PATH", str(FIX))
    prompts.reload_profile()


def run(pieces):
    f, shown = MarkerFilter(), ""
    for p in pieces:
        shown += f.feed(p)
    rest, found = f.finish()
    return shown + rest, found


TEXT = "Two projects.\n\n[[cards: Demo Chat | Career Mentor Marketplace]]\n[[followups: What stack? | Any gaps? | Which is best?]]"


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 11, 1000])
def test_both_markers_split_at_any_chunk_boundary(size):
    shown, found = run([TEXT[i : i + size] for i in range(0, len(TEXT), size)])
    assert shown == "Two projects."
    assert found["cards"] == ["Demo Chat", "Career Mentor Marketplace"]
    assert found["followups"] == ["What stack?", "Any gaps?", "Which is best?"]


def test_no_marker_text_unchanged_even_with_brackets():
    shown, found = run(["See [1] and [[note]] ", "here"])
    assert shown == "See [1] and [[note]] here" and found == {"cards": [], "followups": []}


@pytest.mark.parametrize("bad", ["[[cards Demo Chat]]", "[[cards:", "[[CARDS: Demo Chat", "[[ followups  question one? | q2 ?"])
def test_malformed_markers_are_stripped_not_shown(bad):
    shown, _ = run(["Answer.\n", bad])
    assert shown == "Answer." and "[[" not in shown and "cards" not in shown.lower()


def test_text_after_markers_is_not_lost():
    shown, found = run(["Answer.\n[[followups: a one | b two]]", "\nExtra sentence."])
    assert shown == "Answer.\nExtra sentence." or shown == "Answer.Extra sentence."
    assert found["followups"] == ["a one", "b two"]


def test_caps_cards_and_followups():
    _, found = run(["x\n[[cards: aaaa | bbbb | cccc | dddd]]\n[[followups: a111 | b222 | c333 | d444]]"])
    assert len(found["cards"]) == 3 and len(found["followups"]) == 3


def test_followup_filter_public_api_unchanged():
    f = FollowupFilter()
    out = f.feed("Hi\n\n[[cards: Demo Chat]]\n[[followups: one? | two? ]]")
    rest, follow = f.finish()
    assert out == "Hi" and rest == "" and follow == ["one?", "two?"] and isinstance(follow, list)


# ---------------- card resolution ---------------- #
def test_exact_and_case_insensitive_match_and_unknown_dropped():
    out = cards.resolve_cards(["demo  CHAT", "Totally Invented Project", "Career Mentor Marketplace"])
    assert [c["name"] for c in out] == ["Demo Chat", "Career Mentor Marketplace"]


def test_conservative_fuzzy_match_and_no_false_positive():
    assert [c["name"] for c in cards.resolve_cards(["Career Mentor Marketplaces"])] == ["Career Mentor Marketplace"]
    assert cards.resolve_cards(["Chat", "Marketplace", "Mentor App"]) == []  # partial words are not enough


def test_card_content_and_urls_come_only_from_profile():
    c = {x["name"]: x for x in cards.resolve_cards(["Demo Chat", "Career Mentor Marketplace"])}
    assert c["Demo Chat"]["links"] == {"github": "https://github.com/me/demo-chat"}  # no live key when none exists
    assert c["Career Mentor Marketplace"]["links"] == {"github": "https://github.com/me/cm", "live": "https://cm.example.app"}
    assert len(c["Career Mentor Marketplace"]["highlights"]) == 3
    assert cards.resolve_cards(["Evil Link"])[0]["links"] == {}  # javascript:/data: URLs never become buttons


def test_duplicates_collapse_and_limit_applies():
    assert len(cards.resolve_cards(["Demo Chat", "demo chat", "DEMO CHAT"])) == 1
    assert len(cards.resolve_cards(["Demo Chat", "Career Mentor Marketplace", "Evil Link"], limit=2)) == 2


# ---------------- end to end event order ---------------- #
def test_event_order_tokens_cards_followups_done(monkeypatch):
    async def gen(_):
        for piece in ("Here are ", "two projects.\n", "[[cards: Demo Chat | Nope]]\n", "[[followups: What stack? | Gaps?]]"):
            yield piece

    monkeypatch.setattr(llm, "stream_chat", gen)
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "projects?"}]}, headers={"X-Forwarded-For": "9.9.9.9"})
    events = [json.loads(line) for line in r.text.splitlines()]
    assert [e["type"] for e in events] == ["token", "token", "cards", "followups", "done"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Here are two projects."
    card = events[2]["items"]
    assert [c["name"] for c in card] == ["Demo Chat"]  # "Nope" dropped silently
    assert card[0]["links"] == {"github": "https://github.com/me/demo-chat"}
    assert "[[" not in r.text


def test_prompt_lists_exact_project_names_and_cards_rule():
    chat = prompts.build_chat_system_prompt()
    assert "[[cards:" in chat and "Career Mentor Marketplace" in chat


def test_public_profile_exposes_projects_resume_flag_and_quick_actions():
    body = client.get("/profile/public").json()
    assert [p["name"] for p in body["projects"]] == ["Demo Chat", "Career Mentor Marketplace", "Evil Link"]
    assert body["projects"][2]["links"] == {}  # unsafe URLs filtered here too
    assert body["has_resume"] is False and len(body["quick_actions"]) == 4
    assert "email" not in body["links"]


def test_prompt_has_fixed_structures_for_quick_actions():
    chat = prompts.build_chat_system_prompt()
    assert "Good answer shows" in chat and "One honest limitation" in chat and "exactly 8 questions" in chat
