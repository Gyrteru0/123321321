"""Policy test: this package must not evaluate a model on a held-out test split."""
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def test_no_test_forward_helpers_in_src():
    text = "\n".join(p.read_text() for p in SRC.glob("*.py"))
    assert "evaluate_test" not in text
    assert "test_rmse" not in text
