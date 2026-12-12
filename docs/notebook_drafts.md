# Draft texts removed from analysis.ipynb (10 Dec 2026)

To reuse when writing the final explanations.

---

## 1. Introduction

### Purpose

Star ratings on Google Maps are so compressed (84% of reviews are 5★) that they barely distinguish one restaurant
from another. This project uses text mining on 3,519 Google Maps reviews of 52 Polish restaurants in Warsaw to
identify **what diners actually praise and complain about**, and to examine how this differs by **area, price level
and reviewer language** (Polish vs. foreign languages). The goal is to turn unstructured reviews into **specific,
validated insights** a restaurant owner could act on: which aspects drive complaints, and how a restaurant compares
with its competitors.

### Main assumptions

These are my beliefs before looking at the text, written as a diner. Each one will be tested in the analysis.

**A1. Food is the deal-breaker.** You go to a restaurant to eat. If the food is great and the price is fair, slow
service is easy to forgive; if the service is great but the food is bad, people will complain.
*Test:* which aspect dominates the negative sentences in bad reviews.

**A2. Price is judged as value for money.** A high price is fine if the food and the service are good: you pay for
what you get. Price becomes a complaint when something else goes wrong, and more so in expensive restaurants,
where people expect more.
*Test:* price complaints appear together with food or service complaints more often than on their own, and their
rate grows with the price level.

**A3. Stars hide minor complaints.** Most people give 5 stars when nothing went seriously wrong, not when everything
was perfect. A small inconvenience is not worth taking a star away, but it still shows up in the text.
*Test:* share of 4–5★ reviews that contain at least one negative sentence.

**A4. Polish-speaking diners are the more demanding judges.** Someone who has eaten Polish food all their life knows
what it should taste like; someone from abroad judges it against their own expectations. If a Mexican tells you a
taco place is great, another Mexican will trust it more than someone from Japan would. This should be strongest in
the city centre, where restaurants cater most to foreigners.
*Test:* Polish-language reviews are more negative and more specific about the food than foreign-language reviews,
and the gap is largest in Śródmieście. (Language is not residence: expats may write in English, so I compare
languages, not locals vs. tourists.)

---

## 2. Data

The dataset is built in four steps: find candidate restaurants on Google Maps, select a sample with fixed rules,
collect their reviews, and clean them. Scraped data is frozen and dated (13 November 2026); everything after it
is deterministic.

---

### 2.1 Source and search

Reviews come from **Google Maps**, the platform with the most reviews for Warsaw restaurants. Candidate restaurants
were found with the open-source scraper [`gosom/google-maps-scraper`](https://github.com/gosom/google-maps-scraper),
using three Polish phrasings (*restauracja polska*, *kuchnia polska*, *pierogarnia*) in each of the five districts.
Milk bars (*bar mleczny*) were deliberately not searched: they are subsidised, counter-service canteens with a
different business model and are not competitors of a Polish restaurant.

---

### 2.2 Restaurant selection

`src/select_restaurants.py` applies fixed rules, with no hand-picking:

1. In one of the target districts (Google's `borough` field).
2. A Polish restaurant: main category *Kuchnia polska* or *Pierogarnia*, or a generic restaurant explicitly tagged
   *Kuchnia polska* (*Pierogarnia* alone is not enough there: Google also uses it for Asian dumpling places).
3. Not a milk bar (checked in categories **and** name) and not closed.
4. At least 100 Google reviews, so every restaurant has enough text to analyse.
5. Praga-Północ and Praga-Południe are merged into **Praga**: Praga-Północ alone has only 9 eligible restaurants.
6. A **random** sample of 13 per area (seed 42). Random rather than "most popular", so central areas are not
   represented only by famous tourist restaurants.

---

**Reproducibility check:** re-running the selection from the frozen gosom file gives exactly the saved list.

---

Even before reading any text, the ratings are compressed: almost every restaurant sits between 4.3 and 4.9 stars.

---

### 2.3 Review collection

`src/collect_reviews.py` sends the 52 restaurant URLs to the Apify actor *Google Maps Reviews Scraper*:

- the **100 newest** reviews per restaurant: an unbiased, current sample (Google's "most relevant" order is an
  undocumented ranking);
- **no reviewer data** requested (`personalData: False`): names, IDs and photos are never downloaded;
- a hard spending cap. The real run cost $3.11.

---

**First finding: who writes?** Star distribution of reviews with and without text (%).

---

84% of all reviews are 5★, with or without text, so stars barely separate restaurants. Diners who leave text are
almost twice as likely to give 1★: dissatisfied customers explain themselves. This motivates analysing the text
rather than the stars.

---

### 2.4 Cleaning

`src/clean_reviews.py` produces one row per review:

- keeps only the fields used in the analysis and takes area / district from our own restaurant list;
- removes `<br>` tags and extra whitespace;
- parses the price per person (*"80–100 zł"* → 90; *"Ponad 200 zł"* → 200);
- **drops reviews with fewer than 3 words.** The analysis is about text, and 1–2 word reviews (*"Ok"*, *"Super"*,
  *"Polecam!"*) name no aspect; 155 of those 173 are 5★. Reviews with 3–4 words are kept because they already carry
  aspects (*"Przemiła obsługa, pyszne jedzenie!"*, *"Smaczne, ale coraz drożej."*);
- detects the language with **lingua** and groups it into `pl` / `en` / `other`. Google's own label is kept to cross-check.

---

### 2.5 Exploratory data analysis

**What the table looks like:** columns, types and missing values.

---

#### Reviews per area

---

Polish dominates in every area, but foreign-language reviews are concentrated in Śródmieście. For A4 I compare
Polish-language vs. foreign-language reviewers (any other language), the centre vs. the rest of the city.

---

#### Reviews per price level

Price level belongs to the restaurant: the median price per person reported by its diners (all reviews with a price,
also those without text). Cut points at 40 and 80 zł follow the gaps in the distribution; terciles give the same groups.

---

The three levels are balanced in restaurants: budget (≤ 40 zł per person, 21), mid-range (41–80 zł, 16) and
upscale (> 80 zł, 15).

---

Foreign-language reviewers eat mostly in mid-range and upscale places. Language and price go together, so any
difference between the two groups could be a price effect: for A4 I compare them within the same price level.

---

#### Negative reviews (1–3★) per group

---

Only 376 reviews (11%) are negative, and foreign-language reviewers have just 8–40 per group. Bad reviews alone are
too few to compare groups, so the complaint analysis works on **negative sentences in all reviews**, including the
4–5★ ones.

---

#### Time covered

---

75% of the reviews are from 2026: taking the 100 newest per restaurant means a busy place covers only a few months
(median 3 months in Śródmieście, 20 in Wola). So trends over years, or per area, are not possible. I look at the
trend city-wide, month by month, over the last year only.

---

### Most frequent words

The topic labels and the LDA baseline count words, so I need to know which words are noise. Words are reduced to
their dictionary form first (`src/lemmatize_words.py`, spaCy lemmas), because Polish inflects a lot: *ceny, cenie, cenę* → *cena*.

---

Raw counts are pure filler (*być, i, w, the, and*), so I remove spaCy's Polish and English stopword lists. What is
left still has words that appear everywhere and say nothing about an aspect: *miejsce, restauracja, lokal, polecać,
place, restaurant, recommend, polish, warsaw*. I add them as custom stopwords (`words.CUSTOM_STOPWORDS`). I keep
*jedzenie/food* and *obsługa/service*: they point to an aspect. This only affects counting (topic labels and LDA);
the embeddings use the sentences as written. Limitation: the small Polish model sometimes picks the wrong lemma
(*jedzenie* → *jeść*).

---

### 2.6 Preparation for modelling: one row per sentence

One review can cover different topics in separate sentences: *"The pierogi were amazing. But we waited 50 minutes."*
is praise for the food and a complaint about the service. If I analyse the whole review, the model averages both into
one "mostly positive" result and the complaint disappears. So `src/split_sentences.py` splits every review into sentences,
and each sentence later gets its own topic and sentiment. Every sentence keeps its `review_id`, so I can always go
back to the review, restaurant, area, price level and language.

Cut points: line breaks (many people press Enter instead of writing a full stop), emojis followed by more text, and
full stops handled by **pySBD**, a rule-based splitter that knows abbreviations like *"ok."*, *"np."* or *"ul."*
in each language. Pieces with no letters are dropped; short ones like *"Polecam!"* are kept.

---

## 3. Modelling

### 3.1 Embeddings
Converting the sentences previously splitted to vectors in order to feed the model

---

### 3.2 BERTopic

---

BerTopic does three things:
1-. UMAP: shrinks 384 dimensions because clustering works badly in very high dimensions

2-. HBDSCAN: Groups sentences that are together, each group is a topic, sentences that fit nowhere go to "outliers"

3-.c-TF-IDF: C stands for class, it's like normal TF-IDF but per class instead of using the whole corpus

---

`src/find_topics.py` runs BERTopic on the saved embeddings (`min_topic_size=30`, labels from lemmas without stopwords).
It finds 64 topics, and they make sense: service, waiting, prices, soups, pierogi, atmosphere, even "cash only" and
parking. But they are not usable as they are:

- **Duplicates:** service appears as 0, 7 and 10; "we will come back" as 18, 27 and 42.
- **Not aspects:** many topics are general praise ("super", "polecam", "warto"), occasions or star ratings. They carry
  sentiment, but not *what* the diner is talking about.
- **35% outliers:** a third of the sentences get no topic at all, and some of them are complaints.

So BERTopic is my discovery tool, not my final classifier. I use it to decide **which aspects exist** in the reviews
and group the 64 topics by hand into 5: **Food, Service, Waiting, Price, Place** (plus "none"). Then I label a sample
of sentences by hand and fine-tune a classifier on it, so every sentence gets an aspect and a sentiment.
