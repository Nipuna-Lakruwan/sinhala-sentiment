"""Fine-tune XLM-RoBERTa-large (560M parameters) with LoRA on an 8 GB Apple-silicon Mac.

Full fine-tuning needs ~9 GB (weights + gradients + Adam states); LoRA trains rank-16 adapters on every attention and
feed-forward projection plus the classifier head (~1% of parameters), so it fits.

Training data (chosen on validation with the TF-IDF ablation): train split without theekshana-only rows, plus
romanised (Singlish) copies of its Sinhala-script rows.
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sinhala_sentiment.data import LABELS, ROOT, romanised_copy
from sinhala_sentiment.evaluation import macro_f1, splits

MODEL = "FacebookAI/xlm-roberta-large"
L2I = {l: i for i, l in enumerate(LABELS)}


def batches(texts, labels, tok, bs, shuffle, rng=None):
    idx = rng.permutation(len(texts)) if shuffle else np.arange(len(texts))
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        enc = tok([texts[i] for i in b], truncation=True, max_length=128, padding=True, return_tensors="pt")
        yield enc, (torch.tensor([labels[i] for i in b]) if labels is not None else None)


@torch.no_grad()
def predict(model, tok, texts, dev, bs=64):
    model.eval(); out = []
    for enc, _ in batches(texts, None, tok, bs, False):
        out.append(model(**{k: v.to(dev) for k, v in enc.items()}).logits.float().cpu())
    model.train()
    return torch.cat(out).argmax(1).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training rows")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0); rng = np.random.default_rng(0)
    train, val, tests = splits()
    base = train[~train.train_only]
    tr = pd.concat([base, romanised_copy(base, seed=0)]).sample(frac=1, random_state=0)
    if a.limit:
        tr = tr.head(a.limit)
    vsets = {"val_news": val[val.domain == "news"], "val_codemixed": val[val.domain == "codemixed"],
             "val_news_romanised": romanised_copy(val[val.domain == "news"], seed=7)}
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3, use_safetensors=True)
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.1, task_type="SEQ_CLS",
                     target_modules=["query", "key", "value", "dense"])
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable {trainable/1e6:.1f}M of {total/1e6:.0f}M ({100*trainable/total:.2f}%)", flush=True)
    model.to(dev).train()
    # class weights: neutral dominates code-mixed, positive is rare there
    counts = tr.label.map(L2I).value_counts().sort_index().to_numpy()
    w = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(tr) / a.bs); warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    texts, labels = tr.text.tolist(), tr.label.map(L2I).tolist()
    hist, best, step, t0 = [], -1, 0, time.time()
    out_dir = ROOT / "models" / "xlmr-large-lora"
    for ep in range(a.epochs):
        for enc, y in batches(texts, labels, tok, a.bs, True, rng):
            logits = model(**{k: v.to(dev) for k, v in enc.items()}).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), y.to(dev), weight=w)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); step += 1
            if step % 100 == 0:
                print(f"ep {ep+1} step {step}/{steps} loss {loss.item():.3f} {(time.time()-t0)/step:.2f}s/step", flush=True)
        vs = {k: macro_f1(v.label, [LABELS[i] for i in predict(model, tok, v.text.tolist(), dev)], n_boot=1)["macro_f1"] for k, v in vsets.items()}
        mean = float(np.mean(list(vs.values())))
        hist.append({"epoch": ep + 1, **vs, "mean": mean, "minutes": round((time.time() - t0) / 60, 1)})
        print("VAL", json.dumps(hist[-1]), flush=True)
        if mean > best:
            best = mean; model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    # test with the best epoch's adapter
    from peft import PeftModel
    base_m = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3, use_safetensors=True)
    model = PeftModel.from_pretrained(base_m, out_dir).to(dev)
    res = {"trainable_params": trainable, "total_params": total, "train_rows": len(tr), "history": hist,
           "test": {k: macro_f1(t.label, [LABELS[i] for i in predict(model, tok, t.text.tolist(), dev)]) for k, t in tests.items()}}
    print("TEST", {k: round(v["macro_f1"], 3) for k, v in res["test"].items()}, flush=True)
    (ROOT / "results" / ("xlmr_lora.json" if not a.limit else "xlmr_lora_debug.json")).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
