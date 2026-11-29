"""
Builds the report shown on the report page and in the PDF.

Input: the uploaded DataFrame + which column is which.
Output: one plain dictionary (saved as JSON), so the templates stay simple.
"""

from collections import Counter
from datetime import datetime

import pandas as pd

from config import Config

from .file_io import parse_dates, parse_rating
from .gemini_insights import generate_recommendations
from .themes import RECOMMENDATIONS, THEME_NAMES, find_themes

# Words that appear in almost every review and say nothing about sentiment.
GENERIC_WORDS = {
    "food", "place", "restaurant", "order", "ordered", "get", "go", "come", "also", "one",
    "time", "visit", "try", "really", "would", "like", "us", "dish", "eat", "even",
    "make", "take", "well", "much", "u", "im", "ive", "dont", "rate", "rat", "though", "however",
    "still", "ever", "got", "pick", "call", "twice", "say", "said", "back", "want", "give",
    "not", "no", "never", "without", "nothing", "none", "nobody", "neither", "nor",
}

LABEL_ORDER = ["positive", "neutral", "negative"]


def _pct(part, whole):
    return round(100 * part / whole) if whole else 0


def _word_cloud(cleaned_texts, top_n=12):
    counts = Counter()
    for text in cleaned_texts:
        counts.update(w for w in set(text.split()) if w not in GENERIC_WORDS and len(w) > 2)
    common = counts.most_common(top_n)
    if not common:
        return []
    top, low = common[0][1], common[-1][1]
    span = max(top - low, 1)
    words = [{"word": w, "count": c, "size": round(16 + 22 * (c - low) / span)} for w, c in common]
    # Mix big and small words so it looks like a cloud rather than a sorted list.
    return words[::2] + words[1::2][::-1]


def _examples(df, label, n=3):
    subset = df[df["label"] == label].sort_values("confidence", ascending=False)
    subset = subset[subset["text"].str.len().between(20, 400)]
    seen = set()
    picked = []
    for r in subset.itertuples():
        key = r.text.strip().lower()[:50]
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= n:
            break
    return [
        {"text": r.text, "themes": r.themes, "confidence": round(100 * r.confidence)}
        for r in picked
    ]


def _trend(df):
    dated = df.dropna(subset=["date"])
    if len(dated) < 10:
        return []
    span_days = (dated["date"].max() - dated["date"].min()).days
    freq, fmt = ("MS", "%b %Y") if span_days > 60 else ("W-MON", "%d %b")
    groups = dated.groupby(pd.Grouper(key="date", freq=freq))
    trend = []
    for period, group in groups:
        n = len(group)
        if n == 0:
            continue
        trend.append({
            "label": period.strftime(fmt),
            "n": n,
            "positive": _pct((group["label"] == "positive").sum(), n),
            "negative": _pct((group["label"] == "negative").sum(), n),
        })
    return trend[-12:] if len(trend) >= 2 else []


def _branches(df):
    if df["branch"].isna().all():
        return []
    rows = []
    for name, group in df.dropna(subset=["branch"]).groupby("branch"):
        n = len(group)
        if n < 5:
            continue
        rows.append({
            "name": str(name)[:60],
            "n": n,
            "positive": _pct((group["label"] == "positive").sum(), n),
            "negative": _pct((group["label"] == "negative").sum(), n),
            "avg_rating": round(group["rating"].mean(), 1) if group["rating"].notna().any() else None,
        })
    rows.sort(key=lambda r: r["negative"], reverse=True)
    return rows[:15]


def _recommendations(themes, counts, total, trend):
    recs = []
    for theme in themes:
        if len(recs) == 3:
            break
        if theme["pct"] < 5 or theme["count"] < 2:
            continue
        title, text = RECOMMENDATIONS[theme["name"]]
        recs.append({"title": title, "text": text.format(pct=theme["pct"])})

    if len(trend) >= 3:
        first, last = trend[0]["negative"], trend[-1]["negative"]
        if last - first >= 10:
            recs.append({
                "title": "Act on the recent rise in complaints",
                "text": f"Negative reviews went from {first}% in {trend[0]['label']} to {last}% in "
                        f"{trend[-1]['label']}. Check what changed in that period: staff, menu, suppliers or delivery partner.",
            })

    if not recs:
        if counts["negative"] == 0 or _pct(counts["negative"], total) < 10:
            recs.append({
                "title": "Keep doing what works",
                "text": "Very few reviews are negative. Use the words happy customers repeat in your menu and promotions, "
                        "and keep asking guests for reviews to keep the rating high.",
            })
        else:
            recs.append({
                "title": "Read the negative examples",
                "text": "Complaints don't point to one clear theme. Read the example negative reviews below "
                        "to find specific problems.",
            })
    return recs


def build_report(df, mapping, predictor, filename, max_reviews):
    """Analyse an uploaded table. Returns (report_dict, notes_for_user)."""
    total_rows = len(df)
    data = pd.DataFrame({"text": df[mapping["text"]].fillna("").astype(str).str.strip()})
    data["rating"] = parse_rating(df[mapping["rating"]]) if mapping.get("rating") else float("nan")
    data["date"] = parse_dates(df[mapping["date"]]) if mapping.get("date") else pd.NaT
    data["branch"] = df[mapping["branch"]].str.strip() if mapping.get("branch") else None

    data = data[data["text"].str.len() >= 3]
    skipped = total_rows - len(data)
    truncated = 0
    if len(data) > max_reviews:
        truncated = len(data) - max_reviews
        data = data.head(max_reviews)
    data = data.reset_index(drop=True)

    if data.empty:
        return None, skipped

    predictions = predictor.predict(data["text"].tolist())
    data["label"] = [p["label"] for p in predictions]
    data["confidence"] = [p["confidence"] for p in predictions]
    data["cleaned"] = [p["cleaned"] for p in predictions]
    data["themes"] = data["text"].map(find_themes)

    n = len(data)
    counts = {label: int((data["label"] == label).sum()) for label in LABEL_ORDER}
    pct = {label: _pct(counts[label], n) for label in LABEL_ORDER}

    negative = data[data["label"] == "negative"]
    theme_counts = Counter(t for themes in negative["themes"] for t in themes)
    themes = sorted(
        ({"name": t, "count": theme_counts.get(t, 0), "pct": _pct(theme_counts.get(t, 0), len(negative))}
         for t in THEME_NAMES),
        key=lambda x: x["count"], reverse=True,
    )

    positive = data[data["label"] == "positive"]
    pos_theme_counts = Counter(t for themes in positive["themes"] for t in themes)
    strengths = [
        {"name": t, "pct": _pct(c, len(positive))}
        for t, c in pos_theme_counts.most_common(3)
    ]

    ratings = data["rating"].dropna()
    trend = _trend(data)

    # Donut chart geometry (circle radius 60 -> circumference 377)
    circ = 376.99
    pos_len = circ * counts["positive"] / n
    neu_len = circ * counts["neutral"] / n
    neg_len = circ * counts["negative"] / n
    donut = {
        "positive": [round(pos_len, 1), 0],
        "neutral": [round(neu_len, 1), round(-pos_len, 1)],
        "negative": [round(neg_len, 1), round(-(pos_len + neu_len), 1)],
    }

    words_positive = _word_cloud(positive["cleaned"])
    words_negative = _word_cloud(negative["cleaned"])
    examples_negative = _examples(data, "negative")
    examples_positive = _examples(data, "positive")
    rule_recs = _recommendations(themes, counts, n, trend)

    snapshot = {
        "filename": filename,
        "analysed": n,
        "counts": counts,
        "pct": pct,
        "avg_rating": round(float(ratings.mean()), 1) if len(ratings) else None,
        "themes": themes,
        "strengths": strengths,
        "words_positive": words_positive,
        "words_negative": words_negative,
        "examples_negative": examples_negative,
        "examples_positive": examples_positive,
    }
    gemini_recs, rec_source, gemini_error = generate_recommendations(
        snapshot, Config.GEMINI_API_KEY, Config.GEMINI_MODEL
    )
    recommendations = gemini_recs if gemini_recs else rule_recs

    report = {
        "filename": filename,
        "generated_at": datetime.now().strftime("%d %b %Y, %H:%M"),
        "total_rows": total_rows,
        "skipped": int(skipped),
        "truncated": int(truncated),
        "analysed": n,
        "counts": counts,
        "pct": pct,
        "donut": donut,
        "avg_rating": round(float(ratings.mean()), 1) if len(ratings) else None,
        "rated_reviews": int(len(ratings)),
        "themes": themes,
        "negative_total": int(len(negative)),
        "strengths": strengths,
        "trend": trend,
        "branches": _branches(data),
        "words_positive": words_positive,
        "words_negative": words_negative,
        "examples_negative": examples_negative,
        "examples_positive": examples_positive,
        "recommendations": recommendations,
        "recommendations_source": rec_source or "rules",
        "gemini_error": gemini_error if not rec_source else None,
        "model_name": predictor.model_name,
        "demo_mode": predictor.demo_mode,
    }
    return report, skipped
