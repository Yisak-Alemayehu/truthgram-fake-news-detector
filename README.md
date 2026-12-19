# TruthGram: An AI-Based Fake News Detection System for Ethiopian Telegram Channels

Intro to AI course project (4th-year CS). TruthGram collects or imports Telegram-style posts in **Amharic and English**, preprocesses Ge'ez script text, trains classical ML baselines, and exposes a **CLI** plus a **demo Telegram bot**.

> **Sample data warning:** `data/sample_dataset.csv` is **synthetic illustrative data** generated from templates. It is **not** real verified news from Ethiopian channels. Use it only to run the pipeline in class; for research or deployment, scrape real posts, label them carefully, and retrain.

## Problem statement

Misinformation spreads quickly on Telegram. Fact-checkers such as [HaqCheck](https://haqcheck.org/) and Ethiopia Check review viral claims, but volume is high. TruthGram explores an automated **first-pass signal**: language patterns that often differ between sensational false posts and neutral reporting—always with human verification for important decisions.

## Objectives

1. Scrape recent posts from configurable **public** Ethiopian Telegram channels.
2. Support manual labeling (`real` / `fake`) with a simple CSV workflow.
3. Preprocess **Amharic (Ge'ez)** and English social text.
4. Train and compare **TF-IDF + Logistic Regression**, **Multinomial Naive Bayes**, and **Linear SVM**.
5. Provide `predict` CLI and a **python-telegram-bot** demo with disclaimers.

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Data ingestion]
    TG[Telegram channels]
    COL[collect.py / Telethon]
    RAW[data/raw/*.csv]
    TG --> COL --> RAW
  end

  subgraph label [Labeling]
    SHEET[labeling_sheet.csv]
    LAB[data/labeled posts]
    RAW --> SHEET --> LAB
    SAMPLE[data/sample_dataset.csv]
  end

  subgraph ml [ML pipeline]
    PRE[preprocess.py]
    TR[train.py]
    MOD[models/truthgram_model.joblib]
    REP[reports/confusion_matrix_best.png]
    LAB --> PRE
    SAMPLE --> PRE
    PRE --> TR --> MOD
    TR --> REP
  end

  subgraph serve [Serving]
    CLI[predict.py CLI]
    BOT[bot.py]
    MOD --> CLI
    MOD --> BOT
  end
```

## Folder structure

```
truthgram-fake-news-detector/
├── data/
│   ├── raw/                 # Scraped CSVs (gitignored contents)
│   ├── labeled/             # Your labeled datasets
│   └── sample_dataset.csv   # Synthetic demo data (320 rows)
├── models/
│   └── truthgram_model.joblib
├── reports/
│   └── confusion_matrix_best.png
├── scripts/
│   ├── create_labeling_sheet.py
│   └── generate_sample_dataset.py
├── src/
│   ├── collect.py
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   ├── trusted_sources.py
│   └── bot.py
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

## Trusted sources

Some channels can be listed as **trusted** via `TRUSTED_CHANNELS` in `.env` (comma-separated usernames; default includes `tikvahethiopia` / [Tikvah Ethiopia](https://t.me/tikvahethiopia)).

- **Bot:** a genuine **forward** from a trusted channel (Telegram's `forward_origin`, which the sender cannot fake) is answered as **REAL (trusted source)** with a reason line such as `Source: Tikvah Ethiopia (trusted channel)` instead of the ML score breakdown.
- **Links and mentions do not override the model.** Anyone can paste `t.me/tikvahethiopia` or `@tikvahethiopia` into a fake post, so the model still scores it and the reply adds a note that the link alone doesn't prove the source.
- **CLI:** `python -m src.predict "..."` only sees text, so it never overrides; it adds the same note when a trusted channel is mentioned.
- **Collect / labeling:** scrapes from trusted channels write `label=real` in the raw CSV; `scripts/create_labeling_sheet.py` prefills those rows as `real`.

**Limitation:** this override is a **rule**, not machine learning. A trusted channel can still be wrong; treat the flag as a source prior, not ground truth.

## Labeling guide

### Sheet columns

`python scripts/create_labeling_sheet.py` writes `data/labeled/labeling_sheet.csv`:

| Column | Filled by | Description |
|--------|-----------|-------------|
| `text` | script | Full post body (Amharic, English, or mixed) |
| `channel`, `date` | script | Used by `--split channel` / `--split date` |
| `post_url` | script | `t.me` link to open the original post |
| `suggested_label` | script | `real` for `TRUSTED_CHANNELS` posts. **A hint only**; training ignores it |
| `label` | **you** | `real`, `fake`, or blank (blank rows are skipped by training) |
| `rating` | you | HaqCheck-style rating, when a fact-check exists |
| `source_url` | you | Evidence link (fact-check article, official statement) |
| `note` | you | Anything useful (why you chose the label, doubts) |

Re-running the script after a new scrape is safe: labels you already filled in are kept, and new posts are appended at the end.

### Rating → label rules

Labels come from **evidence**, never from writing style. Use [HaqCheck](https://haqcheck.org/) (every rating is cross-checked by a research editor; disagreements go to a team vote) and Ethiopia Check, plus primary sources.

| Fact-check rating | `label` | Why |
|-------------------|---------|-----|
| False | `fake` | Inaccurate per best available evidence (incl. false context, fabricated) |
| Altered | `fake` | Manipulated photo / video / audio |
| Scam | `fake` | Built to deceive (keep `rating=Scam` so scams can be analyzed separately) |
| True | `real` | Verified; especially valuable because it matches the fakes' topics |
| Misleading | blank | Partly accurate; keep the `rating`, optionally test as `fake` in a separate experiment |
| Partly False | blank | Mix of true and false by definition |
| Satire | blank | Not intended to deceive |

Rules of thumb:

- **Label each post on its own.** Never label a whole channel `fake` (or `real`): the model would learn the channel's style instead of truthfulness.
- **No evidence, no label.** Opinion, commentary, ads, greetings and anything you are unsure about stay blank. A blank row costs nothing; a wrong label hurts.
- **Don't label by "red flags"** such as all-caps or "share before deleted". If those decide the label, the model just learns your rule back and its scores mean nothing.
- Always fill `source_url` for `fake` rows, so every fake label can be checked.

### Fake examples from HaqCheck

Few scraped posts can be *proven* fake, so `python scripts/collect_haqcheck.py` collects HaqCheck's fact-checks (English, Amharic, Afaan Oromo, Tigrinya) through its public WordPress API and writes `data/raw/haqcheck_YYYYMMDD.csv`. Re-run `scripts/create_labeling_sheet.py` to append them.

- `rating` is read from each article's conclusion and the exact sentence is kept in `rating_evidence`, so every rating can be checked; it is left blank when no clear verdict is found. The rating maps to `suggested_label` with the table above.
- `text_source=quote` means `text` is the claim's own words quoted in the article. `text_source=lead` means it is HaqCheck's opening paragraph. **Prefer `quote` rows for training**: lead paragraphs are written in fact-checker style ("A Facebook post claimed…"), and a model trained on them can learn "fact-check wording = fake" instead of anything about the claims.
- HaqCheck rates very few claims True, so the `real` side still comes from news channels. Every HaqCheck row has `channel=haqcheck`, so `--split channel` would put all of them on one side; use `--split random` or `--split date` with this data.

### Train on the sheet

```bash
python -m src.train --data data/labeled/labeling_sheet.csv --split channel   # or --split date
```

Never commit rows with personal data or secrets.

## Setup (Linux)

```bash
git clone https://github.com/Yisak-Alemayehu/truthgram-fake-news-detector.git
cd truthgram-fake-news-detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.train
python -m src.predict "Breaking news from official sources today"
pytest
```

## Setup (Windows)

```powershell
git clone https://github.com/Yisak-Alemayehu/truthgram-fake-news-detector.git
cd truthgram-fake-news-detector
py -3.10 -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
python -m src.predict "Breaking news from official sources today"
pytest
```

## Commands reference

| Task | Command |
|------|---------|
| Train on sample data | `python -m src.train` |
| Train with a channel / date hold-out | `python -m src.train --data data/labeled/labeling_sheet.csv --split channel` (or `--split date`) |
| Predict one post | `python -m src.predict "your text here"` |
| Run tests | `pytest` |
| Scrape channels | Copy `.env.example` → `.env`, then `python -m src.collect` |
| Collect HaqCheck fact-checks | `python scripts/collect_haqcheck.py` (writes `data/raw/haqcheck_*.csv`) |
| Run bot | Set `BOT_TOKEN` in `.env`, then `python -m src.bot` (text, captions, **multi-photo albums**) |

### Telegram credentials (owner only)

1. **Telethon (scraping):** [my.telegram.org](https://my.telegram.org/apps) → `API_ID`, `API_HASH`. First `collect` run asks for phone login; creates `truthgram_scraper.session` (gitignored).
2. **Bot:** Message [@BotFather](https://t.me/BotFather) → `/newbot` → `BOT_TOKEN`.
3. Set `TELEGRAM_CHANNELS=tikvahethiopia,channel_a,channel_b` (public usernames without `@`).
4. Optional: set `TRUSTED_CHANNELS=tikvahethiopia` (default if unset). Matching is case-insensitive and accepts `@user` or `t.me` links.

Do **not** commit `.env` or `*.session` files.

## Fact-check matching (evidence before word patterns)

The word-pattern model only learns which words appear more often in fake than in real training posts; it cannot check facts. So before it runs, TruthGram looks for the post's claim among fact-checks that people have already done (`src/factcheck_match.py`):

1. **Verified trusted forward** (e.g. a real forward from Tikvah) → REAL (trusted source).
2. **Strong match (similarity ≥ 50%) with a HaqCheck fact-check** → the verdict follows HaqCheck's rating (False / Altered / Scam → FAKE, True → REAL), with the checked claim and the article link. The model's verdict is still shown as a weaker signal.
3. **Related match (35–50%)** → shown as "related fact-check you may want to read"; it never changes the verdict.
4. **No match** → the model's verdict, clearly marked as word patterns only.

Fact-checks come from `python scripts/collect_haqcheck.py` (newest `data/raw/haqcheck_*.csv`, or set `FACTCHECK_PATH`). Matching uses character n-gram TF-IDF, so it handles Amharic word forms, but it only matches within a language and finds close wording better than loose paraphrase. The thresholds were calibrated on 1,180 scraped Telegram posts: at 50% none of them matched a fact-check by chance, while 86% of fact-checked claims embedded in longer, unrelated posts were still found.

**Limitation:** a post that *debunks* a claim uses the same words as the claim, so it can match too; the reply says so.

Explanations hide stopwords (e.g. ላይ, እና, the, of) so that the listed words carry meaning (`src/stopwords.py`).

## Evaluation method

`src/train.py` is set up so the numbers mean something once real data is in:

- **De-duplication before splitting.** Posts that are identical after cleaning are kept once; posts labelled both `real` and `fake` are dropped. This stops the test set from containing copies of training posts.
- **Split modes (`--split`).** `random` (stratified), `channel` (no channel appears in both train and test, so the model can't win by recognizing a channel's style), `date` (train on older posts, test on the newest 20%).
- **Cross-validation.** 5-fold CV (grouped by channel for `--split channel`) reports mean ± std for every model.
- **Majority-class baseline.** A classifier that always predicts the most common label is reported next to the real models; anything worth reporting must clearly beat it.
- All metrics are written to `reports/metrics.json`.

Labeling sheets keep the `channel` and `date` columns from scraping so these splits work on real data.

## Results on sample data (hold-out 20% test split)

Trained on `data/sample_dataset.csv`: 320 synthetic rows, of which only **163 are unique** after de-duplication. All three models tied on F1 (5-fold CV: 1.000 ± 0.000; majority baseline accuracy ≈ 0.49); **Logistic Regression** was saved as the default artifact.

| Model | Accuracy | Precision (fake) | Recall (fake) | F1 (fake) |
|-------|----------|------------------|---------------|-----------|
| Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 |
| Multinomial Naive Bayes | 1.000 | 1.000 | 1.000 | 1.000 |
| Linear SVM | 1.000 | 1.000 | 1.000 | 1.000 |

A perfect score here **does not show the model detects misinformation**. The synthetic posts come from a handful of templates, and the fake templates use sensational wording the real ones never do, so any bag-of-words model separates them. Treat this as proof the pipeline runs end to end; report `--split channel` or `--split date` results on real labeled posts.

Confusion matrix: `reports/confusion_matrix_best.png`.

## Preprocessing details

- Remove URLs, `@mentions`, emojis.
- Strip ASCII and **Ethiopic** punctuation (።፣፤…).
- Optional Amharic normalization: ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ.
- Lowercase English; whitespace collapsed.

## Limitations

- Bag-of-words models miss deep semantics and cross-lingual context.
- Synthetic labels do not reflect Ethiopian politics or breaking events.
- Trusted-source overrides are deterministic rules, not model evidence.
- Scraping is limited to **public** channels; respect Telegram ToS and privacy law.
- No multimodal checks (images, video deepfakes).

## Future work

- Fine-tune **XLM-RoBERTa** or **AfroXLMR** on labeled Amharic–English posts.
- Active learning loop for labelers.
- Integrate HaqCheck APIs or manual review queue.
- Deploy bot on a small VPS with retraining cron jobs.

## License & academic use

Built for classroom demonstration. Cite fact-checkers when presenting real-world claims; TruthGram output is **not** a substitute for professional journalism or legal decisions.