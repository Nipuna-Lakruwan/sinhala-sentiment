"""TF-IDF character n-grams + logistic regression, with and without unverified theekshana-only rows and with
romanised training copies (for Singlish)."""
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from sinhala_sentiment.data import ROOT, romanised_copy
from sinhala_sentiment.evaluation import macro_f1, splits


def val_sets(val):
    return {"val_news": val[val.domain == "news"], "val_codemixed": val[val.domain == "codemixed"],
            "val_news_romanised": romanised_copy(val[val.domain == "news"], seed=7)}


def run(train, tests):
    m = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2, sublinear_tf=True, max_features=300_000),
                      LogisticRegression(C=4, max_iter=3000, class_weight="balanced"))
    m.fit(train.text, train.label)
    return {k: macro_f1(t.label, m.predict(t.text)) for k, t in tests.items()}


def main() -> None:
    train, val, tests = splits()
    variants = {"all_train": train, "without_theekshana_only": train[~train.train_only],
                "all_train+romanised": pd.concat([train, romanised_copy(train, seed=0)])}
    res = {}
    for name, tr in variants.items():
        res[name] = {"train_rows": len(tr), **run(tr, {**val_sets(val), **tests})}
        print(name, len(tr), {k: round(v["macro_f1"], 3) for k, v in res[name].items() if isinstance(v, dict)}, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "tfidf.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
