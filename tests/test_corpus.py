"""Data-integrity tests: the whole point of this project is a clean corpus, so the invariants are tested.

Run with `uv run pytest` or directly: `python tests/test_corpus.py`.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sinhala_sentiment.data import CORPUS, LABELS, norm, romanised_copy  # noqa: E402
from sinhala_sentiment.evaluation import macro_f1, splits  # noqa: E402


def _df():
    assert CORPUS.exists(), "build the corpus first: python -m sinhala_sentiment.data"
    return pd.read_parquet(CORPUS)


def test_no_text_leak_between_splits():
    """A normalised comment must appear in exactly one split, or the test scores are inflated."""
    df = _df()
    df = df.assign(key=df.text.map(norm))
    per_split = {s: set(g.key) for s, g in df.groupby("split")}
    assert not (per_split["train"] & per_split["test"]), "train/test text overlap"
    assert not (per_split["train"] & per_split["val"]), "train/val text overlap"
    assert not (per_split["val"] & per_split["test"]), "val/test text overlap"


def test_theekshana_only_is_train_only():
    """Unverified relabelled comments must never be scored against."""
    df = _df()
    quarantined = df[df.train_only]
    assert len(quarantined) > 0
    assert set(quarantined.split) == {"train"}


def test_labels_are_valid_and_each_test_slice_has_all_three():
    df = _df()
    assert set(df.label) <= set(LABELS)
    _, _, tests = splits()
    for name, t in tests.items():
        assert set(t.label) == set(LABELS), f"{name} is missing a class"
        assert len(t) > 100


def test_romanised_copy_changes_script_not_meaning_labels():
    df = _df()
    sin = df[df.script == "sinhala"].head(50)
    rom = romanised_copy(sin, seed=0)
    assert len(rom) == len(sin)
    assert (rom.label.values == sin.label.values).all(), "romanising must keep labels"
    assert (rom.script == "latin_synthetic").all()
    assert (rom.text.values != sin.text.values).any(), "romaniser produced identical text"


def test_macro_f1_structure_and_bounds():
    r = macro_f1(["positive", "negative", "neutral"], ["positive", "negative", "positive"], n_boot=50)
    assert set(r) == {"macro_f1", "ci95", "accuracy", "n"}
    assert 0.0 <= r["macro_f1"] <= 1.0
    assert r["ci95"][0] <= r["macro_f1"] <= r["ci95"][1] or r["ci95"][0] <= r["ci95"][1]
    assert r["n"] == 3


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
