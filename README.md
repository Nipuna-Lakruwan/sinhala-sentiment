# Sinhala and Singlish sentiment: the romanised half is the hard half

Sentiment classification for Sri Lankan social-media comments in **Sinhala script**, in **romanised Sinhala
(Singlish)**, and in **code-mixed Sinhala-English**. The interesting result is not the top score. It is the gap
between scripts: a model that reads native Sinhala well falls apart on the same sentences typed in Singlish, and a
simple fix recovers most of that loss.

![Romanised Singlish is the hard part](figures/headline_romanised_gap.svg)

## Why this is not just "train a classifier"

Most of the work here is in the data, not the model.

- **Four public datasets, and some are the same data.** `Azri-Muhsin/sinhala-news-comment-sentiment` is a
  byte-for-byte copy of `sinhala-nlp/sinhala-sentiment-analysis`. `theekshana/...` re-annotates thousands of the same
  comments and flips 1,560 of them from neutral to negative. Merging these naively leaks test sentences into training
  and double-counts opinions. Every text is Unicode-normalised and deduplicated on a normalised key before anything is
  split, so the same comment never appears in two splits.
- **Disputed labels are quarantined.** Where `theekshana` disagrees with the original `sinhala-nlp` label, the original
  is kept. Comments that exist *only* in `theekshana` have unverified labels, so they are used for training only, never
  for validation or test, and their effect is measured separately.
- **Leak-free, domain-aware splits.** Splits are stratified by label within each domain (news vs code-mixed). The test
  set is scored exactly once.
- **Three test slices, not one number.** Native Sinhala news comments; real code-mixed telecom comments (University of
  Moratuwa); and the news comments passed through a noisy romaniser, i.e. the *same* comments retyped in Singlish. Every
  score is macro-F1 with a 95% bootstrap confidence interval.

## Results

Macro-F1 (3 classes: negative / neutral / positive) on held-out test sets, with 95% bootstrap CIs.

| Approach | Sinhala news | Code-mixed (real Singlish) | News romanised (synthetic Singlish) |
|---|---|---|---|
| Char TF-IDF + logistic regression, native script only | 0.668 [0.638, 0.697] | 0.710 [0.678, 0.742] | 0.385 [0.354, 0.417] |
| **Char TF-IDF + LR, + romanised training copies** | 0.654 [0.624, 0.683] | 0.680 [0.643, 0.718] | **0.628 [0.595, 0.654]** |
| bge-m3 embeddings (560M) + logistic regression | 0.663 [0.631, 0.693] | 0.668 [0.637, 0.699] | 0.489 [0.456, 0.521] |
| Qwen2.5-7B-Instruct, few-shot (local, Ollama, 200 sampled/slice) | 0.520 [0.443, 0.589] | 0.542 [0.457, 0.620] | 0.427 [0.351, 0.491] |

![Three test slices, four approaches](figures/model_comparison.svg)

### What the numbers say

1. **Romanised Singlish is where models break.** A char n-gram model trained only on native Sinhala scores 0.67 on
   Sinhala news but **0.39** on the identical comments typed in Singlish, a 28-point drop. The letters are different
   (Sinhala block vs Latin), so a model that never saw romanised text has almost nothing to match on.
2. **Adding romanised training copies recovers it.** Romanising the Sinhala-script training rows with an open
   transliterator and adding them to the training set lifts romanised test F1 from 0.39 to **0.63**, for a cost of only
   about 1 point on native Sinhala. This is the practical recommendation for anyone deploying on Sri Lankan comments,
   where users freely switch scripts.
3. **A 560M multilingual transformer does not beat a char n-gram here.** bge-m3 embeddings plus logistic regression
   match TF-IDF on native Sinhala (0.66 vs 0.67) and are *worse* on code-mixed text. On romanised text bge-m3 (0.49)
   beats the no-augmentation baseline but still loses to the augmented char model (0.63). Subword-aware embeddings help
   with unseen scripts, but not as much as simply showing the model romanised text.
4. **A general 7B LLM is not a shortcut here.** Qwen2.5-7B-Instruct (3-bit, running locally in Ollama) scores
   0.52 few-shot on Sinhala news, below both the char n-gram and the embedding model, and only 0.43 on romanised text.
   Few-shot beats zero-shot by about 4 to 5 points, but a general instruction model with no exposure to Sri Lankan
   sentiment conventions trails a task-specific classifier trained on a few thousand labelled comments.
5. **Quarantining the unverified labels was the right call.** Keeping `theekshana`-only rows out of validation and test
   avoids scoring the model against labels we could not trust.

## Data

All four datasets are public on the Hugging Face Hub and are downloaded, pinned to a commit, by `scripts/download.py`:

- [sinhala-nlp/sinhala-sentiment-analysis](https://huggingface.co/datasets/sinhala-nlp/sinhala-sentiment-analysis) — Sinhala news comments.
- [NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset](https://huggingface.co/datasets/NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset) — code-mixed telecom comments, University of Moratuwa.
- [theekshana/sinhala-news-sentiment-classification](https://huggingface.co/datasets/theekshana/sinhala-news-sentiment-classification) — a re-annotation of the above, used train-only.
- [Azri-Muhsin/sinhala-news-comment-sentiment](https://huggingface.co/datasets/Azri-Muhsin/sinhala-news-comment-sentiment) — verified to be a copy of sinhala-nlp, not loaded.

Romanisation uses the rule-based transliterator from
[singlish-sinhala-translit](https://github.com/Nipuna-Lakruwan/singlish-sinhala-translit).

## Reproduce

```bash
git clone https://github.com/Nipuna-Lakruwan/sinhala-sentiment
cd sinhala-sentiment
uv sync

uv run python scripts/download.py          # fetch the four datasets (pinned commits)
uv run python -m sinhala_sentiment.data     # build the deduplicated, split corpus
uv run python scripts/baseline_tfidf.py     # char TF-IDF + LR, the three training variants
uv run python scripts/embed_bge_m3.py       # bge-m3 embeddings + LR
uv run python scripts/llm_zero_shot.py       # Qwen2.5-7B zero/few-shot via local Ollama
uv run python scripts/make_figures.py        # render the SVG figures
```

The optional XLM-RoBERTa-large LoRA fine-tune is in `scripts/train_xlmr_lora.py` (rank-16 adapters, gradient
checkpointing, fits an 8 GB Apple-silicon Mac); it downloads the 560M base model from the Hub on first run.

## License

Code under the MIT License. The underlying datasets keep their own licenses (see each dataset page above).
