import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import resume_to_profile as r  # noqa: E402

RESUME = ("Asha Test\nasha@example.com github.com/asha\nSkills: Python, FastAPI, SQL\n"
          "Acme Labs - Intern, built a REST API with Python. " * 3 + "B.Tech at Demo University")


def test_ground_draft_drops_invented_items():
    draft = {"contact": {"email": "asha@example.com", "github": "github.com/other"},
             "skills": {"languages": ["Python", "Rust"], "other": ["SQL"]},
             "experience": [{"company": "Acme Labs"}, {"company": "Google"}],
             "education": [{"institution": "Demo University"}], "projects": []}
    out, dropped = r.ground_draft(draft, RESUME)
    assert out["skills"]["languages"] == ["Python"]
    assert [e["company"] for e in out["experience"]] == ["Acme Labs"]
    assert out["contact"]["github"] == "" and out["contact"]["email"] == "asha@example.com"
    assert any("Rust" in d for d in dropped) and any("Google" in d for d in dropped)


def test_missing_and_diff():
    assert "contact.linkedin" in r.missing_fields({"contact": {"email": "a@b.c"}})
    assert any("live" in m for m in r.missing_fields({}))
    lines = r.diff_summary({"skills": {"languages": ["Python"]}}, {"skills": {"languages": ["Python", "Go"]}})
    assert any("Go" in x for x in lines)


def test_never_overwrites_profile_and_writes_draft(tmp_path, capsys):
    txt = tmp_path / "cv.txt"
    txt.write_text(RESUME)
    j = tmp_path / "x.json"
    j.write_text(json.dumps({"name": "Asha Test", "skills": {"languages": ["Python"]}}))
    assert r.main([str(txt), "--from-json", str(j), "--out", str(r.PROFILE)]) == 2
    out = tmp_path / "draft.json"
    assert r.main([str(txt), "--from-json", str(j), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["skills"]["languages"] == ["Python"]
    assert "Still missing" in capsys.readouterr().out
