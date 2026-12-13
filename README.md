# Beyond the star rating: what diners really complain about in Warsaw's Polish restaurants

Text mining of 5,200 Google Maps reviews of 52 Polish restaurants in Warsaw: what diners complain about and praise beyond the star rating, and how it differs by area, price level and reviewer language (Polish vs. English).

The point of view is a restaurant owner's: *what do customers dislike most about my place, and how do I compare with my competitors?*

> Course project for **Text and Social Media Mining**, University of Warsaw, winter semester 2026/27. Work in progress.

## How it works

Each review is split into sentences, and every sentence gets two labels from two independent branches: **what it is about** (aspect) and **whether it is good or bad** (sentiment).

```mermaid
flowchart LR
    A[5,200 Google Maps reviews<br/>52 restaurants] --> B[3,519 reviews<br/>≥3 words]
    B --> C[11,212 sentences]
    C --> D[MiniLM embeddings]
    D --> E[BERTopic<br/>64 topics]
    E --> F[Hand mapping<br/>5 aspects]
    C --> G[XLM-R<br/>sentiment]
    F --> H[sentence × aspect × sentiment]
    G --> H
    H --> I[Complaint rates by<br/>area · price · language · restaurant]
```

| Step | Tool | Script |
|---|---|---|
| Clean reviews, detect language, price level | lingua | [clean_reviews.py](src/clean_reviews.py) |
| Split into sentences | pySBD | [split_sentences.py](src/split_sentences.py) |
| Sentence embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | [embed_sentences.py](src/embed_sentences.py) |
| Discover topics | BERTopic (UMAP + HDBSCAN + c-TF-IDF) | [find_topics.py](src/find_topics.py) |
| Group topics into Food, Service, Waiting, Price, Place | hand mapping | [map_aspects.py](src/map_aspects.py) |
| Sentiment per sentence | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | [score_sentiment.py](src/score_sentiment.py) |
| Reference labels for evaluation (480 sentences) | Gemini API | [label_with_llm.py](src/label_with_llm.py) |

## Project structure

```
pipeline.py                      runs every step below in order, with one command
requirements.txt                 exact package versions
data/
  raw/                           (not published, except the queries)
    gosom_queries.txt            Google Maps searches used to find candidate restaurants
    gosom_polish_<date>.json     candidate restaurants
    apify_reviews_<date>.json    raw reviews
  processed/                     files marked * contain review text and are not published
    selected_restaurants.csv     the 52 restaurants analysed
    reviews_clean.csv *          clean reviews, one row per review
    sentences.csv *              one row per sentence
    sentence_lemmas.csv *        lemmas per sentence (only for topic labels and word counts)
    embeddings.npy *             one 384-dimension vector per sentence
    sentence_topics.csv          BERTopic topic of each sentence
    topic_info.csv               size and keywords of each topic
    topic_aspects.csv            topic -> aspect mapping
    sentence_sentiment.csv       XLM-R sentiment of each sentence
    llm_labels.csv               Gemini reference labels (480 sentences)
    manual_check.csv             second annotator's labels (50 sentences)
src/
  select_restaurants.py          selection rules and random sample
  collect_reviews.py             review collection via Apify
  clean_reviews.py               cleaning, language detection, price level, filtering
  split_sentences.py             one row per sentence
  embed_sentences.py             sentence embeddings (multilingual MiniLM)
  lemmatize_words.py             lemmas and stopwords for word counts
  find_topics.py                 BERTopic topics
  map_aspects.py                 topics grouped by hand into 5 aspects
  score_sentiment.py             sentiment per sentence (XLM-R)
  label_with_llm.py              reference labels for the evaluation (Gemini API)
  charts.py                      shared chart style for the notebook
notebooks/
  analysis.ipynb                 the analysis: data, modelling, evaluation
docs/
  figures/                       charts used in this README and in the report
  notebook_drafts.md             draft text for the report
```

## Data

- **Source:** public Google Maps reviews, collected on 13 November 2026.
- **Sample:** 52 Polish restaurants (13 in each of Śródmieście, Mokotów, Wola and Praga), selected at random from all eligible restaurants with fixed rules. See `src/select_restaurants.py`.
- **Reviews:** the 100 newest per restaurant (5,200), of which 3,519 have at least 3 words of text and are analysed.
- **Privacy:** no reviewer names, IDs or photos are collected. Review text is not published in this repository; the frozen dataset is available to the course instructor.

## How to reproduce

**Setup** (Windows / PowerShell, Python 3.12):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

**Run everything**, from the project root:

```powershell
.venv\Scripts\python pipeline.py              # all analysis steps (~15 min on a laptop CPU, mostly XLM-R)
.venv\Scripts\python pipeline.py --notebook   # same, then re-runs notebooks/analysis.ipynb
.venv\Scripts\python pipeline.py --from find_topics   # resume from one step
```

The pipeline starts from the raw files collected on 13 November 2026 and runs: select restaurants → clean → split sentences → lemmatize → embed → find topics → map aspects → score sentiment. Every step uses fixed rules and `random_state=42`, so the same input gives the same output.

**Frozen steps (not re-run by the pipeline).** These depend on external services and on the day they run, so re-running them gives a different dataset. Their outputs are kept as they were:

| Step | Command | Needs | Output |
|---|---|---|---|
| Find candidate restaurants | `docker run --rm -v "${PWD}/data:/data" gosom/google-maps-scraper -input /data/raw/gosom_queries.txt -results /data/raw/gosom_polish_2026-11-13.json -json -lang pl -depth 10 -exit-on-inactivity 3m` | [Docker](https://www.docker.com/), [gosom/google-maps-scraper](https://github.com/gosom/google-maps-scraper) | `data/raw/gosom_polish_2026-11-13.json` |
| Collect reviews | `.venv\Scripts\python src\collect_reviews.py` | [Apify](https://apify.com/) account, `APIFY_TOKEN` in `.env` (full run ≈ $3) | `data/raw/apify_reviews_2026-11-13.json` |
| Reference labels | `.venv\Scripts\python src\label_with_llm.py` | Gemini API key, `GEMINI_API_KEY` in `.env` (free tier) | `data/processed/llm_labels.csv` |

**Data access.** The raw reviews are not published in this repository (see [Data](#data)). The frozen dataset is shared with the course instructor; anyone else can collect a new one with the two collection steps above and run the same pipeline on it.
