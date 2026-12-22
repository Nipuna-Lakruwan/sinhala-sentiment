"""Merge every open Sinhala/Singlish sentiment dataset into one de-duplicated corpus with leak-free splits.

Several public datasets are copies of each other (one is byte-identical to another; a third contains 8.5k of the
same comments), so naive merging puts test sentences in training. Here every text is normalised and duplicates are
collapsed before splitting.

The theekshana set relabels many sinhala-nlp comments (1,560 "neutral" become "negative"). Where they overlap, the
original sinhala-nlp label is kept; theekshana-only comments are used for training only, never for validation or
test, and their effect is measured separately.
"""
import glob
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, CORPUS = ROOT / "data" / "raw", ROOT / "data" / "corpus.parquet"
LABELS = ["negative", "neutral", "positive"]


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", str(t)).replace("‍", "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t)).strip()


def sinhala_share(t: str) -> float:
    t = str(t)
    letters = [c for c in t if c.isalpha()]
    return sum("඀" <= c <= "෿" for c in letters) / max(len(letters), 1)


def load_raw() -> pd.DataFrame:
    rows = []
    for f in ("train", "test"):
        d = pd.read_csv(RAW / f"sinhala-nlp__sinhala-sentiment-analysis/{f}.tsv", sep="\t")
        rows.append(pd.DataFrame({"text": d.comment_phrase, "label": d.comment_sentiment.str.lower(), "source": "sinhala-nlp"}))
    th = pd.read_parquet(glob.glob(str(RAW / "theekshana__*/data/*.parquet"))[0])
    rows.append(pd.DataFrame({"text": th.comment, "label": th.simplified_label, "source": "theekshana"}))
    # Azri-Muhsin's set is an exact copy of sinhala-nlp (verified), so it adds nothing and is not loaded
    u = pd.read_csv(RAW / "NLPC-UOM__Sinhala-English-Code-Mixed-Code-Switched-Dataset/sentence-level-annotation.csv")
    u = u[u.Sentiment.isin(["Positive", "Negative", "Neutral"])]
    rows.append(pd.DataFrame({"text": u.Sentence, "label": u.Sentiment.str.lower(), "source": "uom-codemixed"}))
    return pd.concat(rows, ignore_index=True)


def build(seed: int = 0) -> pd.DataFrame:
    df = load_raw().dropna()
    df["key"] = df.text.map(norm)
    df = df[df.key.str.len() >= 2]
    prio = {"sinhala-nlp": 0, "uom-codemixed": 1, "theekshana": 2}
    df["prio"] = df.source.map(prio)
    # drop texts whose copies disagree *within the same source* (annotator inconsistency)
    inner = df.groupby(["key", "source"]).label.nunique().gt(1)
    bad = set(inner[inner].index.get_level_values(0))
    df = df[~df.key.isin(bad)]
    g = df.sort_values("prio").groupby("key", sort=False)
    first = g.first().reset_index()
    srcs = g.source.agg(lambda s: "+".join(sorted(set(s))))
    first["sources"] = srcs.reindex(first.key).values
    agree = pd.Series(True, index=first.index)
    first["script"] = np.where(first.text.map(sinhala_share) >= 0.5, "sinhala", "latin")
    # domain decides the evaluation slice: news comments (Sinhala script) vs code-mixed telecom comments
    first["domain"] = np.where(first.sources.str.contains("uom"), "codemixed", "news")
    rng = np.random.default_rng(seed)
    first["split"] = "train"
    # theekshana-only rows have unverified labels: training only
    first["train_only"] = first.sources == "theekshana"
    for (dom, lab), idx in first[~first.train_only].groupby(["domain", "label"]).groups.items():
        idx = rng.permutation(np.array(idx))
        n = len(idx); first.loc[idx[: int(0.1 * n)], "split"] = "test"; first.loc[idx[int(0.1 * n): int(0.2 * n)], "split"] = "val"
    stats = {"raw_rows": int(len(load_raw())), "unique": int(len(first)), "dropped_inconsistent_within_source": len(bad),
             "theekshana_only_train_rows": int(first.train_only.sum())}
    return first[["text", "label", "domain", "script", "sources", "train_only", "split"]], stats


def romanised_copy(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Noisy Singlish versions of Sinhala-script rows, made with the romaniser from singlish-sinhala-translit."""
    from singlish.romanize import romanize_words
    rng = random.Random(seed)
    out = df[df.script == "sinhala"].copy()
    out["text"] = [" ".join(romanize_words(t.split(), rng)) for t in out.text]
    out["script"] = "latin_synthetic"
    return out
