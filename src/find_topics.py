"""Group sentences into topics with BERTopic, using the saved sentence embeddings.

Steps inside BERTopic:
  1. UMAP reduces the 384-dimension vectors to 5, because clustering fails in many dimensions.
  2. HDBSCAN groups sentences that sit close together; each group is a topic.
     Sentences that fit no group get topic -1 (outliers).
  3. c-TF-IDF finds the most typical words of each topic, to label it.
The grouping uses only the embeddings (sentences as written). The labels are counted on the
lemmas without stopwords (src/lemmatize_words.py), so "ceny"/"cenie" count as one word and "nie"/"the" do not.
UMAP is random, so random_state is fixed to make the topics reproducible.

Input : data/processed/sentences.csv, data/processed/embeddings.npy,
        data/processed/sentence_lemmas.csv
Output: data/processed/sentence_topics.csv  (review_id, sentence_no, topic; no text)
        data/processed/topic_info.csv       (one row per topic: size and top words)

Usage:
    python src/find_topics.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

import lemmatize_words as words

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SENTENCES = PROCESSED / "sentences.csv"
EMBEDDINGS = PROCESSED / "embeddings.npy"
OUT_TOPICS = PROCESSED / "sentence_topics.csv"
OUT_INFO = PROCESSED / "topic_info.csv"

RANDOM_STATE = 42
MIN_TOPIC_SIZE = 30   # default is 10, which gave 193 topics with many duplicates


def main():
    sentences = pd.read_csv(SENTENCES)
    vectors = np.load(EMBEDDINGS)
    lemmas = pd.read_csv(words.OUT)["lemmas"].fillna("")
    assert len(vectors) == len(sentences) == len(lemmas), "re-run src/embed_sentences.py and src/lemmatize_words.py"

    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                      metric="cosine", random_state=RANDOM_STATE)
    vectorizer = CountVectorizer(stop_words=list(words.STOPWORDS))
    model = BERTopic(
        umap_model=umap_model,
        vectorizer_model=vectorizer,
        min_topic_size=MIN_TOPIC_SIZE,
        language="multilingual",   # "english" deletes every letter outside A-Z (ł, ą, ę...)
    )
    # Embeddings are given, so the texts passed here are only used for the c-TF-IDF labels.
    topics, _ = model.fit_transform(lemmas.tolist(), embeddings=vectors)

    out = sentences[["review_id", "sentence_no"]].assign(topic=topics)
    out.to_csv(OUT_TOPICS, index=False)
    info = model.get_topic_info()[["Topic", "Count", "Name"]]
    info.to_csv(OUT_INFO, index=False, encoding="utf-8-sig")

    print(f"{info['Topic'].ne(-1).sum()} topics, "
          f"outliers: {(out['topic'] == -1).mean():.0%} of sentences")
    print(info.head(25).to_string(index=False))


if __name__ == "__main__":
    main()
