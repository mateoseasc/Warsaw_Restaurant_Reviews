"""Adds sentiment analysis to the sentences coming from split_sentences.py, using XLM-RoBERTa

Input: data/processed/sentences.csv
Output: data/processed/sentence_sentiment.csv
"""

from pathlib import Path

import pandas as pd
from transformers import pipeline

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = ROOT / "data" / "processed" / "sentences.csv"
OUT = ROOT / "data" / "processed" / "sentence_sentiment.csv"
MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

def main():
    sentences = pd.read_csv(SENTENCES)
    classifier = pipeline("sentiment-analysis",model = MODEL)
    results = classifier(sentences["sentence"].tolist(),batch_size=64,truncation=True)
    out = sentences[["review_id","sentence_no"]].copy()
    out["sentiment"] = [r["label"] for r in results]
    out["score"] = [r["score"] for r in results]

    out.to_csv(OUT, index=False)
    print(out["sentiment"].value_counts(normalize=True))

if __name__ == "__main__":
    main()