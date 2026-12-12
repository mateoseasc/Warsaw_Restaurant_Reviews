"""Turn every sentence into a vector that represents its meaning.

Model: paraphrase-multilingual-MiniLM-L12-v2 (sentence-transformers)
  - multilingual with one shared space: "długo czekaliśmy" and "we waited long" land close
    together, so the topics are built across all languages at once;
  - trained on paraphrases, i.e. on sentence meaning, which fits short review sentences;
  - small (384 dimensions) and fast enough for ~11k sentences on a laptop CPU.
Vectors are L2-normalised, so cosine similarity is a plain dot product.

Input : data/processed/sentences.csv
Output: data/processed/embeddings.npy  (one row per sentence, same order as sentences.csv;
        gitignored because of its size)

Usage:
    python src/embed_sentences.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = ROOT / "data" / "processed" / "sentences.csv"
OUT = ROOT / "data" / "processed" / "embeddings.npy"

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main():
    sentences = pd.read_csv(SENTENCES)
    model = SentenceTransformer(MODEL)
    vectors = model.encode(
        sentences["sentence"].tolist(),
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    np.save(OUT, vectors.astype(np.float32))
    print(f"{vectors.shape[0]} sentences x {vectors.shape[1]} dimensions -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
