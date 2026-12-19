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

- **Bot:** a forward from a trusted channel (`forward_origin` / channel username), or text/caption/entities that link to one (`@name`, `t.me/...`, `telegram.me/...`, `t.me/s/...`), is answered as **REAL (trusted source)** with a reason line such as `Source: Tikvah Ethiopia (trusted channel)` instead of the ML score breakdown.
- **CLI:** `python -m src.predict "..."` applies the same **link** rule when the input text mentions a trusted channel.
- **Collect / labeling:** scrapes from trusted channels write `label=real` in the raw CSV; `scripts/create_labeling_sheet.py` prefills those rows as `real`.

**Limitation:** this override is a **rule**, not machine learning. A trusted channel can still be wrong; treat the flag as a source prior, not ground truth.

## Labeling guide

### CSV schema

| Column | Description |
|--------|-------------|
| `text` | Full post body (Amharic, English, or mixed) |
| `label` | `real` or `fake` (lowercase) |

Example:

```csv
text,label
"According to the ministry press release...",real
"BREAKING!!! Share before deleted!!!",fake
```

### Workflow

1. Scrape: `python -m src.collect` (needs Telethon credentials).
2. Create sheet: `python scripts/create_labeling_sheet.py`
3. Open `data/labeled/labeling_sheet.csv` in Excel or Google Sheets.
4. For each row, assign `real` or `fake` using evidence:
   - **HaqCheck** and **Ethiopia Check** for debunks and verified stories.
   - Primary sources (government portals, reputable outlets), not anonymous forwards.
   - Red flags for `fake`: all-caps urgency, “share before deleted,” unverified “leaks,” miracle cures.
5. Save as e.g. `data/labeled/posts_labeled.csv` and train:

   ```bash
   set TRAIN_DATA_PATH=data/labeled/posts_labeled.csv   # Windows CMD
   export TRAIN_DATA_PATH=data/labeled/posts_labeled.csv  # Linux/macOS
   python -m src.train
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
| Predict one post | `python -m src.predict "your text here"` |
| Run tests | `pytest` |
| Scrape channels | Copy `.env.example` → `.env`, then `python -m src.collect` |
| Run bot | Set `BOT_TOKEN` in `.env`, then `python -m src.bot` (text, captions, **multi-photo albums**) |

### Telegram credentials (owner only)

1. **Telethon (scraping):** [my.telegram.org](https://my.telegram.org/apps) → `API_ID`, `API_HASH`. First `collect` run asks for phone login; creates `truthgram_scraper.session` (gitignored).
2. **Bot:** Message [@BotFather](https://t.me/BotFather) → `/newbot` → `BOT_TOKEN`.
3. Set `TELEGRAM_CHANNELS=tikvahethiopia,channel_a,channel_b` (public usernames without `@`).
4. Optional: set `TRUSTED_CHANNELS=tikvahethiopia` (default if unset). Matching is case-insensitive and accepts `@user` or `t.me` links.

Do **not** commit `.env` or `*.session` files.

## Results on sample data (hold-out 20% test split)

Trained on `data/sample_dataset.csv` (320 synthetic rows). All three models tied on F1; **Logistic Regression** was saved as the default artifact.

| Model | Accuracy | Precision (fake) | Recall (fake) | F1 (fake) |
|-------|----------|------------------|---------------|-----------|
| Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 |
| Multinomial Naive Bayes | 1.000 | 1.000 | 1.000 | 1.000 |
| Linear SVM | 1.000 | 1.000 | 1.000 | 1.000 |

High scores are expected on templated synthetic data. Real channel data will be noisier; report honest metrics after labeling.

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