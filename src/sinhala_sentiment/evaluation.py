"""Test sets and macro-F1 with bootstrap CIs.

Three test sets:
- news: Sinhala-script news comments (sinhala-nlp labels)
- codemixed: real Singlish / code-mixed telecom comments (University of Moratuwa)
- news_romanised: the news test set passed through the noisy romaniser, i.e. the same comments typed in Singlish
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .data import CORPUS, LABELS, romanised_copy


def splits():
    df = pd.read_parquet(CORPUS)
    tests = {"news": df[(df.split == "test") & (df.domain == "news")],
             "codemixed": df[(df.split == "test") & (df.domain == "codemixed")]}
    tests["news_romanised"] = romanised_copy(tests["news"], seed=123)
    return df[df.split == "train"], df[df.split == "val"], tests


def macro_f1(y, p, n_boot: int = 1000, seed: int = 0) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    f = f1_score(y, p, labels=LABELS, average="macro")
    rng = np.random.default_rng(seed)
    bs = [f1_score(y[i], p[i], labels=LABELS, average="macro") for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return {"macro_f1": float(f), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "accuracy": float((y == p).mean()), "n": int(len(y))}
