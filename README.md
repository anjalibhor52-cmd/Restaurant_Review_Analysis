# ReviewLens — Web app

Field Project · T.Y. B.Sc. Data Science 2025–26  
New Arts, Commerce and Science College (Autonomous), Ahmednagar

Flask app to analyse restaurant reviews: single-review check, CSV/Excel upload, PDF report, optional Gemini tips.

---

## Project structure (web only)

```
restaurant-review-analysis/
├── app/                    Flask application
│   ├── app.py              routes
│   ├── config.py           settings
│   ├── analysis/           sentiment, themes, reports, Gemini
│   ├── models/             sentiment_model.joblib + metrics.json
│   ├── static/             CSS, JS, samples, EDA chart images
│   ├── templates/          HTML pages
│   ├── uploads/  reports/  temporary (auto-deleted)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env                    Gemini key (optional)
```

---

## Run with Docker (recommended)

```bash
docker compose build
docker compose up
```

Open http://localhost:5000

Put your Gemini API key in `.env` for AI-written “What to fix first” sections.

---

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
cd app
python app.py
```

Open http://127.0.0.1:5000

**Model file:** `app/models/sentiment_model.joblib` must be present or the app runs in VADER demo mode.

**PDF on Windows:** if WeasyPrint is not installed, use the browser print view → Save as PDF. Docker includes full PDF support.

Try upload: `app/static/samples/sample_reviews.csv`

---

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | (empty) | Tailored “What to fix first” from each upload |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model name |
| `MAX_UPLOAD_MB` | 10 | Max upload size |
| `MAX_REVIEWS` | 20000 | Max reviews per file |
| `SECRET_KEY` | placeholder | Change before production |

---

## How reports work

- **Sentiment:** TF-IDF + trained classifier (Naive Bayes in bundled model)
- **Themes:** keyword rules (delivery, service, food, …)
- **Recommendations:** Gemini if `GEMINI_API_KEY` is set, else rule-based text
