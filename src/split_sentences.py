"""Split each clean review into sentences, so every sentence can get its own topic and sentiment.

A review often mixes ideas ("Great pierogi. But we waited 50 minutes."); one vector or one
sentiment per review would average them out. Cut points, in order:
  1. Line breaks: many reviewers press Enter instead of writing a full stop.
  2. Emojis followed by more text: "pyszne 😍 obsługa wolna" -> two pieces.
  3. pySBD, a rule-based sentence splitter with abbreviation rules per language, so "ok.",
     "np.", "ul." or "4.5" do not cause false cuts. Languages pySBD does not cover use English.
Pieces with no letters (an emoji alone, "!!!") are dropped; short ones ("Polecam!") are kept.

Input : data/processed/reviews_clean.csv
Output: data/processed/sentences.csv  (contains review text: gitignored)

Usage:
    python src/split_sentences.py
"""
import re
from pathlib import Path

import pandas as pd
import pysbd
from pysbd.languages import LANGUAGE_CODES

ROOT = Path(__file__).resolve().parents[1]
REVIEWS = ROOT / "data" / "processed" / "reviews_clean.csv"
OUT = ROOT / "data" / "processed" / "sentences.csv"

EMOJI = "\U0001F300-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF️‍"
AFTER_EMOJI = re.compile(rf"(?<=[{EMOJI}])\s+(?=\S)")
HAS_LETTER = re.compile(r"[^\W\d_]")
# pySBD misses some Polish abbreviations ("ok." = about, "np." = e.g.): if a piece ends with one
# and the next starts with a digit or lowercase letter, it was a false cut and is merged back.
ABBREVIATION_END = re.compile(r"\b(ok|np|ul|godz|tj|tzn|m\.in|min|zł)\.$", re.IGNORECASE)
CONTINUES = re.compile(r"^[\d\W]*[a-ząćęłńóśźż\d]")

_segmenters = {}


def segmenter(lang):
    lang = lang if lang in LANGUAGE_CODES else "en"
    if lang not in _segmenters:
        _segmenters[lang] = pysbd.Segmenter(language=lang, clean=False)
    return _segmenters[lang]


def merge_false_cuts(pieces):
    merged = []
    for piece in pieces:
        if merged and ABBREVIATION_END.search(merged[-1]) and CONTINUES.match(piece):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


def split_review(text, lang):
    pieces = []
    for line in text.split("\n"):
        for chunk in AFTER_EMOJI.split(line):
            pieces.extend(merge_false_cuts([p.strip() for p in segmenter(lang).segment(chunk)]))
    return [p for p in pieces if HAS_LETTER.search(p)]


def main():
    reviews = pd.read_csv(REVIEWS)
    rows = []
    for r in reviews.itertuples():
        for i, sentence in enumerate(split_review(r.text, r.lang), start=1):
            rows.append({"review_id": r.review_id, "sentence_no": i, "sentence": sentence})
    sentences = pd.DataFrame(rows)
    sentences["n_words"] = sentences["sentence"].str.split().str.len()
    sentences.to_csv(OUT, index=False, encoding="utf-8-sig")

    per_review = sentences.groupby("review_id").size()
    print(f"{len(reviews)} reviews -> {len(sentences)} sentences -> {OUT.relative_to(ROOT)}")
    print(f"sentences per review: median {per_review.median():.0f}, max {per_review.max()}")
    print(f"words per sentence: median {sentences['n_words'].median():.0f}, "
          f"under 3 words: {(sentences['n_words'] < 3).mean():.0%}")


if __name__ == "__main__":
    main()
