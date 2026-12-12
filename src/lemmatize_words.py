"""Word-level tools for the counting-based steps: frequency check, BERTopic labels and LDA.

The embeddings use the sentences as written. Only the steps that count words use this module:
  - lemmas: Polish inflects a lot ("ceny", "cenie", "cenę"), so words are reduced to their
    dictionary form ("cena") with spaCy. Polish and English get their own model; other
    languages are only lowercased.
  - stopwords: spaCy's Polish and English lists, plus custom words that appear everywhere in
    restaurant reviews and say nothing (chosen in the notebook from the frequency check).

Input : data/processed/sentences.csv, data/processed/reviews_clean.csv (for the language)
Output: data/processed/sentence_lemmas.csv  (contains review words: gitignored)

Usage:
    python src/lemmatize_words.py
"""
from collections import Counter
from pathlib import Path

import pandas as pd
import spacy
from spacy.lang.en.stop_words import STOP_WORDS as EN_STOPWORDS
from spacy.lang.pl.stop_words import STOP_WORDS as PL_STOPWORDS

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SENTENCES = PROCESSED / "sentences.csv"
REVIEWS = PROCESSED / "reviews_clean.csv"
OUT = PROCESSED / "sentence_lemmas.csv"

SPACY_MODELS = {"pl": "pl_core_news_sm", "en": "en_core_web_sm"}

# Chosen from the frequency check in the notebook (section 2.5): frequent everywhere, say nothing.
# Words that point to an aspect ("jedzenie", "obsługa", "food", "service") are kept.
CUSTOM_STOPWORDS = {
    "miejsce", "restauracja", "lokal", "polecać", "mieć",
    "place", "restaurant", "recommend", "polish", "warsaw", "highly", "definitely",
}

STANDARD_STOPWORDS = PL_STOPWORDS | EN_STOPWORDS
STOPWORDS = STANDARD_STOPWORDS | CUSTOM_STOPWORDS


def lemmatize(texts, lang):
    """Return one string of lowercase lemmas per text (only words, no numbers or punctuation)."""
    if lang not in SPACY_MODELS:
        return [" ".join(w for w in t.lower().split() if w.isalpha()) for t in texts]
    nlp = spacy.load(SPACY_MODELS[lang], disable=["parser", "ner"])
    return [" ".join(tok.lemma_.lower() for tok in doc if tok.is_alpha)
            for doc in nlp.pipe(texts, batch_size=256)]


def top_words(texts, n=20, stopwords=frozenset()):
    """Most frequent words in a list of texts, ignoring the given stopwords."""
    counts = Counter(w for t in texts for w in str(t).split() if w not in stopwords)
    return pd.Series(dict(counts.most_common(n)), name="count")


def main():
    sentences = pd.read_csv(SENTENCES)
    langs = pd.read_csv(REVIEWS, usecols=["review_id", "lang"])
    sentences = sentences.merge(langs, on="review_id", how="left", validate="many_to_one")

    sentences["lemmas"] = ""
    for lang, group in sentences.groupby("lang"):
        sentences.loc[group.index, "lemmas"] = lemmatize(group["sentence"].tolist(), lang)

    out = sentences[["review_id", "sentence_no", "lang", "lemmas"]]
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(out)} sentences lemmatised -> {OUT.relative_to(ROOT)}")
    print("example:", sentences.loc[sentences["lang"] == "pl", ["sentence", "lemmas"]].head(3).values.tolist())


if __name__ == "__main__":
    main()
