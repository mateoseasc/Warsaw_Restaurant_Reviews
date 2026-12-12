"""Label a sample of sentences with an LLM (Gemini): aspect + sentiment.

These labels are the reference ("silver standard") to evaluate the two branches of the
pipeline: BERTopic + hand mapping (aspect) and XLM-R (sentiment). They are validated by
hand on a smaller sample before being trusted.

Input : data/processed/sentences.csv, data/processed/sentence_topics.csv
Output: data/processed/llm_labels.csv  (review_id, sentence_no, aspect, sentiment; no text)

Needs GEMINI_API_KEY in .env. About 500 public review sentences are sent to the Gemini API.

Usage:
    python src/label_with_llm.py
"""
import time 

from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

import map_aspects as asp

from typing import Literal
from pydantic import BaseModel

from google import genai
from google.genai import types


ROOT = Path(__file__).resolve().parents[1]
SENTENCES = ROOT / "data" / "processed" / "sentences.csv"
SENTENCE_TOPICS = ROOT / "data" / "processed" / "sentence_topics.csv"
OUT = ROOT / "data" / "processed" / "llm_labels.csv"

N_PER_ASPECT = 80      # 6 groups (5 aspects + none) x 80 = 480 sentences
BATCH_SIZE = 50        # sentences per request (free tier allows few requests per day)
RANDOM_STATE = 42

MODEL = "gemini-3.5-flash-lite"
PROMPT = """You will receive sentences from Google Maps reviews of Polish restaurants in Warsaw.
Most sentences are in Polish or English; a few are in other languages (German, Ukrainian, Russian...).
Each sentence comes from a longer review but must be judged on its own.
For every sentence, assign one aspect and one sentiment.

ASPECTS (choose exactly one):
- Food: taste, quality, dishes, portions, temperature of the food, drinks, coffee, the menu.
- Service: staff and waiters, friendliness, professionalism, how guests are treated.
- Waiting: time to be seated, to order or to get the food; speed of service.
- Price: prices, value for money, bill, payment methods (e.g. cash only).
- Place: atmosphere, interior, decoration, music, garden, space, noise, cleanliness, parking, location.
- none: the sentence is not about any specific aspect (general praise or criticism,
  "I recommend it", "we will come back", the occasion of the visit, star ratings).
If a sentence mentions several aspects, choose the one the sentence is mainly about;
if one of them is criticised, choose the criticised one.

SENTIMENT (choose exactly one: positive, neutral, negative):
Judge from the point of view of the restaurant owner.
- positive: praise, something the owner should keep doing.
- negative: a complaint or problem, even if mild, polite or sarcastic.
- neutral: a fact or description with no judgement.

EXAMPLES:
- "We waited 50 minutes for the soup." -> Waiting, negative
- "Nie czekaliśmy długo." -> Waiting, positive
- "Ceny zaskakująco niskie jak na tak duże porcje." -> Price, positive
- "Kawa zrobiona ze spalonego węgla o smaku kawy." -> Food, negative
- "Płatność tylko gotówką." -> Price, negative
- "Polecam!" -> none, positive
- "Byliśmy tu na obiedzie z rodziną." -> none, neutral
"""
class Label(BaseModel):
    id: int
    aspect: Literal["Food","Service","Waiting","Price","Place","none"]
    sentiment: Literal["positive","neutral","negative"]

class Labels(BaseModel):
    labels: list[Label]

def sample_sentences():
    """chooses 480 aspect-wise balanced sentences (80 per aspect) to feed Gemini."""
    topics = pd.read_csv(SENTENCE_TOPICS)
    topics["aspect"] = topics["topic"].map(asp.aspect_of)
    sentences = pd.read_csv(SENTENCES)
    df = topics.merge(sentences, on=["review_id", "sentence_no"])
    sample = df.groupby("aspect").sample(n=N_PER_ASPECT, random_state=RANDOM_STATE)
    return sample[["review_id", "sentence_no", "sentence"]] #It's important to keep the label outside of the model

def label_batch(client, batch):
    # one line per sentence: "id: text"
    lines = "\n".join(f"{i}: {s}" for i, s in zip(batch.index, batch["sentence"]))

    response = client.models.generate_content(
        model=MODEL,
        contents=lines,
        config={
            "system_instruction": PROMPT,
            "response_mime_type": "application/json",
            "response_json_schema": Labels.model_json_schema(),
        },
    )
    labels = Labels.model_validate_json(response.text).labels

    # safety check: one answer per sentence, with the same ids
    assert sorted(l.id for l in labels) == sorted(batch.index), "LLM skipped or invented ids"
    return labels

def main(n_batches=None):
    load_dotenv(ROOT / ".env")
    # reads GEMINI_API_KEY from the environment; retries when Gemini is overloaded
    client = genai.Client(
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=6,                      # tries up to 6 times
                initial_delay=10,                # first wait: 10 s
                max_delay=120,                   # never waits more than 2 min
                http_status_codes=[429, 503],    # only "too many requests" and "overloaded"
            )
        )
    )

    sample = sample_sentences()
    batches = [sample.iloc[i:i + BATCH_SIZE] for i in range(0, len(sample), BATCH_SIZE)]
    batches = batches[:n_batches]    # None = all of them; 1 = test with a single batch

    # resume: skip batches already saved by an earlier (interrupted) run
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["review_id", "sentence_no"])
    done_keys = set(zip(done["review_id"], done["sentence_no"]))

    for k, batch in enumerate(batches, start=1):
        if set(zip(batch["review_id"], batch["sentence_no"])) <= done_keys:
            continue
        rows = []
        for label in label_batch(client, batch):
            row = sample.loc[label.id]
            rows.append({"review_id": row["review_id"], "sentence_no": row["sentence_no"],
                         "aspect": label.aspect, "sentiment": label.sentiment})
        # save after every batch, so an error never loses finished work
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"batch {k}/{len(batches)} done")
        time.sleep(5)                # pause: the free tier allows few requests per minute

    print(f"{len(pd.read_csv(OUT))} sentences labelled -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
