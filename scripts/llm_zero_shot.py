"""Zero-shot and few-shot sentiment with a 7B instruction-tuned LLM running locally in Ollama (Qwen2.5-7B-Instruct,
3-bit). Few-shot shows 6 labelled training comments (2 per class: one Sinhala script, one Singlish). A fixed random
sample of each test set (n=200) because each answer takes a few seconds on the laptop."""
import json
import re

import numpy as np
import requests

from sinhala_sentiment.data import LABELS, ROOT
from sinhala_sentiment.evaluation import macro_f1, splits

MODEL = "qwen2.5:7b-instruct-q3_K_S"
PROMPT = ("Classify the sentiment of this social-media comment. It may be in Sinhala, in Sinhala typed with English "
          "letters (Singlish), English, or a mix.\nAnswer with exactly one word: positive, negative or neutral.\n\n"
          "Comment: {text}\nSentiment:")


def few_shot_prefix(train):
    rows = []
    for lab in LABELS:
        for dom in ("news", "codemixed"):
            ex = train[(train.label == lab) & (train.domain == dom) & (train.text.str.len().between(20, 120))].sample(1, random_state=1)
            rows.append(f"Comment: {ex.text.iloc[0]}\nSentiment: {lab}")
    return "Examples:\n\n" + "\n\n".join(rows) + "\n\nNow classify:\n"


def ask(text, prefix=""):
    prompt = PROMPT.split("Comment:")[0] + prefix + "Comment: {text}\nSentiment:".format(text=text[:600])
    r = requests.post("http://localhost:11434/api/generate", json={"model": MODEL, "prompt": prompt,
                      "stream": False, "keep_alive": "30m", "options": {"temperature": 0, "num_predict": 4}}, timeout=300)
    m = re.search(r"positive|negative|neutral", r.json()["response"].lower())
    return m.group(0) if m else "neutral"


def main(n=200) -> None:
    train, _, tests = splits()
    prefix = few_shot_prefix(train[~train.train_only])
    res = {}
    for mode, pre in (("zero_shot", ""), ("few_shot", prefix)):
        res[mode] = {}
        for k, t in tests.items():
            s = t.sample(min(n, len(t)), random_state=0)
            preds = [ask(txt, pre) for txt in s.text]
            res[mode][k] = macro_f1(s.label, preds)
            print(mode, k, round(res[mode][k]["macro_f1"], 3), flush=True)
    (ROOT / "results" / "llm_zero_shot.json").write_text(json.dumps({"model": MODEL, "sample_per_test": n, **res}, indent=2))


if __name__ == "__main__":
    main()
