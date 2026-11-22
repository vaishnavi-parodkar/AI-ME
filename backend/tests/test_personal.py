"""Offline tests for the personal / HR answers layer (prompt assembly + isolation from technical grounding)."""
import json
import os
import sys
from pathlib import Path

FIX = Path(__file__).parent / "fixtures" / "sample_profile.json"
os.environ.setdefault("PROFILE_PATH", str(FIX))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import prompts


@pytest.fixture
def profile_with(monkeypatch, tmp_path):
    def make(personal):
        d = json.loads(FIX.read_text())
        d["personal"] = personal
        p = tmp_path / "p.json"
        p.write_text(json.dumps(d))
        monkeypatch.setenv("PROFILE_PATH", str(p))
        prompts.reload_profile()
    yield make
    monkeypatch.setenv("PROFILE_PATH", str(FIX))
    prompts.reload_profile()


def test_block_present_when_answer_given():
    prompts.reload_profile()
    chat = prompts.build_chat_system_prompt()
    jd = prompts.build_jd_system_prompt("n0nce")
    for text in (chat, jd):
        assert "<personal_answers>" in text
        assert "I over-engineer early designs" in text  # weakness answer rendered
        assert "availability" in text and "Can join from July 2027." in text
    assert "weaknesses_and_how_im_improving: NOT PROVIDED" not in chat
    assert "relocation_and_work_mode: NOT PROVIDED" in chat  # other keys still flagged


def test_not_provided_instruction_when_empty(profile_with):
    profile_with({"weaknesses_and_how_im_improving": ""})
    chat = prompts.build_chat_system_prompt()
    assert "weaknesses_and_how_im_improving: NOT PROVIDED" in chat
    assert "hasn't shared that yet" in chat  # the instruction the model follows for NOT PROVIDED keys


def test_missing_personal_object_is_all_not_provided(profile_with):
    profile_with(None)
    block = prompts.personal_block()
    assert block.count("NOT PROVIDED") == len(prompts.PERSONAL_KEYS)


def test_salary_faq_is_dropped_and_never_reaches_a_prompt():
    prompts.reload_profile()
    assert "SECRET-SALARY-NUMBER" not in prompts.build_chat_system_prompt()
    assert "SECRET-SALARY-NUMBER" not in prompts.build_jd_system_prompt("x")
    assert any(x["question"] == "Favourite editor?" for x in prompts.load_personal()["faq"])


def test_salary_rule_in_chat_prompt():
    assert "best discussed with" in prompts.build_chat_system_prompt()


def test_personal_text_is_not_technical_evidence():
    prompts.reload_profile()
    assert "over-engineer" not in prompts.profile_text_blob()
    assert "over-engineer" not in prompts.grounding_blob()
    assert "over-engineer" in prompts.personal_blob()
    assert "personal" not in prompts.load_profile()  # never part of the <profile> block


def test_list_values_are_joined(profile_with):
    profile_with({"work_style": ["pair programming", "written specs"]})
    assert "pair programming; written specs" in prompts.personal_block()
