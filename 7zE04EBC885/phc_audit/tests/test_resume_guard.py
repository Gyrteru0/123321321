"""Policy: this package has no resume-across-SHA trainer."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_resume_trainer():
    py = list((ROOT / "src").glob("*.py"))
    blob = "\n".join(p.read_text() for p in py)
    assert "resume_from" not in blob
    assert "load_checkpoint" not in blob
