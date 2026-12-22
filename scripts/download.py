"""Download every Sinhala / Singlish sentiment dataset used here, pinned to a commit."""
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset": ("4f05454", ["sentence-level-annotation.csv"]),
    "sinhala-nlp/sinhala-sentiment-analysis": ("583b5f5", ["train.tsv", "test.tsv"]),
    "Azri-Muhsin/sinhala-news-comment-sentiment": ("abbf98f", ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]),
    "theekshana/sinhala-news-sentiment-classification": ("9212b67", ["data/train-00000-of-00001-a4d7a9299f0ce415.parquet"]),
}

if __name__ == "__main__":
    for repo, (rev, files) in SOURCES.items():
        for f in files:
            for attempt in range(10):
                try:
                    p = hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=RAW / repo.replace("/", "__"))
                    print("ok", p); break
                except Exception as e:
                    print("retry", repo, f, type(e).__name__)
