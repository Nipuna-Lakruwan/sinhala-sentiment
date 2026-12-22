"""Embed every text with bge-m3 (568M parameters) running locally in Ollama, then train logistic regression on top."""
import json
import time

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression

from sinhala_sentiment.data import ROOT, romanised_copy
from sinhala_sentiment.evaluation import macro_f1, splits

CACHE = ROOT / "data" / "emb"


def embed(texts, name, batch=64):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"bge_m3_{name}.npy"
    if p.exists():
        return np.load(p)
    out, t0 = [], time.time()
    for i in range(0, len(texts), batch):
        r = requests.post("http://localhost:11434/api/embed", json={"model": "bge-m3", "input": list(texts[i:i + batch]),
                                                                    "keep_alive": "30m"}, timeout=600)
        out.append(np.array(r.json()["embeddings"], np.float32))
        if i % (batch * 50) == 0:
            print(f"{name} {i + batch}/{len(texts)} {(i + batch) / (time.time() - t0):.0f}/s", flush=True)
    e = np.concatenate(out); np.save(p, e); return e


def main() -> None:
    train, val, tests = splits()
    rom = romanised_copy(train, seed=0)
    X = {"train": embed(train.text.tolist(), "train"), "train_rom": embed(rom.text.tolist(), "train_rom")}
    Xt = {k: embed(t.text.tolist(), f"test_{k}") for k, t in tests.items()}
    keep = ~train.train_only.to_numpy(); keep_r = ~rom.train_only.to_numpy()
    Xtr = np.vstack([X["train"][keep], X["train_rom"][keep_r]])
    ytr = pd.concat([train.label[keep], rom.label[keep_r]])
    vs = {"val_news": val[val.domain == "news"], "val_codemixed": val[val.domain == "codemixed"],
          "val_news_romanised": romanised_copy(val[val.domain == "news"], seed=7)}
    Xv = {k: embed(v.text.tolist(), k) for k, v in vs.items()}
    res = {"train_rows": int(len(ytr)), "validation": {}}
    best = None
    for C in (0.5, 2, 8):  # regularisation chosen on validation
        m = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(Xtr, ytr)
        v = float(np.mean([macro_f1(vs[k].label, m.predict(Xv[k]), n_boot=1)["macro_f1"] for k in vs]))
        res["validation"][f"C={C}"] = v; print("val C", C, round(v, 3), flush=True)
        if best is None or v > best[0]:
            best = (v, C, m)
    res["chosen_C"] = best[1]
    res["test"] = {k: macro_f1(t.label, best[2].predict(Xt[k])) for k, t in tests.items()}
    print("TEST", {k: round(v["macro_f1"], 3) for k, v in res["test"].items()}, flush=True)
    (ROOT / "results" / "bge_m3.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
