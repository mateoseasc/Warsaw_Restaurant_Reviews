"""Group the 64 BERTopic topics into 5 business aspects, by hand.

Aspects = Google's sub-ratings (Food, Service, Atmosphere -> "Place") + Waiting (A1, slow service)
+ Price (A2). A topic gets an aspect if it describes something about the restaurant that the
owner can act on; general praise, "we will come back", occasions or star talk go to "none"
(they keep their sentiment, but have no aspect). Outliers (topic -1) also go to "none".

The topic numbers come from src/find_topics.py with random_state=42. If find_topics.py is re-run with
other settings the numbers change and this mapping must be redone (checked by an assert).

Input : data/processed/topic_info.csv, data/processed/sentence_topics.csv
Output: data/processed/topic_aspects.csv  (topic, aspect, count, name; no review text)

Usage:
    python src/map_aspects.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TOPIC_INFO = PROCESSED / "topic_info.csv"
SENTENCE_TOPICS = PROCESSED / "sentence_topics.csv"
OUT = PROCESSED / "topic_aspects.csv"

ASPECTS = ["Food", "Service", "Waiting", "Price", "Place"]

TOPIC_TO_ASPECT = {
    "Food": [2, 3, 11, 12, 13, 14, 17, 19, 21, 24, 25, 28, 30, 34, 37, 39, 40, 45, 54, 55,
             58, 60, 62, 63],
    "Service": [0, 7, 10, 61],
    "Waiting": [9, 56],
    "Price": [6, 33, 41],
    "Place": [4, 5, 16, 38, 46, 49, 57],
}
N_TOPICS = 64


def aspect_of(topic):
    for aspect, topics in TOPIC_TO_ASPECT.items():
        if topic in topics:
            return aspect
    return "none"


def main():
    info = pd.read_csv(TOPIC_INFO)
    assert info["Topic"].ne(-1).sum() == N_TOPICS, "topics changed: redo the mapping"

    info["aspect"] = info["Topic"].map(aspect_of)
    out = info.rename(columns={"Topic": "topic", "Count": "count", "Name": "name"})
    out[["topic", "aspect", "count", "name"]].to_csv(OUT, index=False, encoding="utf-8-sig")

    sentences = pd.read_csv(SENTENCE_TOPICS)
    shares = sentences["topic"].map(aspect_of).value_counts(normalize=True)
    print(f"mapping -> {OUT.relative_to(ROOT)}")
    print("sentences per aspect (outliers count as none):")
    print(shares.reindex(ASPECTS + ["none"]).map("{:.0%}".format).to_string())


if __name__ == "__main__":
    main()
