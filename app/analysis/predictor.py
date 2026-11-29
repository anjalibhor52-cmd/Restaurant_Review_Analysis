"""
Loads the trained sentiment model and makes predictions.

If no trained model file exists in app/models/, the app falls back to VADER
so you can still try every page (demo mode).
The pages show a "demo mode" notice when this happens.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer

from .preprocess import clean_text

log = logging.getLogger(__name__)

LABELS = ["negative", "neutral", "positive"]

# Words that are negative or positive in a restaurant review but that VADER's
# general-purpose dictionary does not score. Used only for highlighting.
RESTAURANT_NEGATIVE = {
    "slow", "cold", "late", "stale", "bland", "oily", "soggy", "raw", "burnt",
    "undercooked", "overcooked", "overpriced", "expensive", "delayed", "delay",
    "missing", "tasteless", "rude", "dirty", "unhygienic", "waiting", "salty",
    "cramped", "noisy", "costly",
}
RESTAURANT_POSITIVE = {
    "tasty", "delicious", "yummy", "fresh", "friendly", "crispy", "flavourful",
    "flavorful", "polite", "quick", "prompt", "affordable", "generous", "cozy",
    "lovely", "amazing", "great", "awesome", "excellent",
}


class SentimentPredictor:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.vader = SentimentIntensityAnalyzer()
        self.pipeline = None
        self.model_name = "VADER (demo mode)"
        self.trained_on = None
        self.metrics = None
        self.demo_mode = True
        self._load()

    def _load(self):
        if not self.model_path.exists():
            log.warning("No model at %s, using VADER demo mode.", self.model_path)
            return
        try:
            bundle = joblib.load(self.model_path)
            self.pipeline = bundle["pipeline"]
            self.model_name = bundle.get("model_name", "Trained model")
            self.trained_on = bundle.get("trained_on")
            self.metrics = bundle.get("metrics")
            self.demo_mode = False
            log.info("Loaded model '%s' from %s", self.model_name, self.model_path)
        except Exception:  # a broken or incompatible file should not crash the app
            log.exception("Could not load %s, using VADER demo mode.", self.model_path)
            self.pipeline = None

    # ---------- scores ----------

    def vader_score(self, text):
        return self.vader.polarity_scores(str(text))["compound"]

    @staticmethod
    def textblob_score(text):
        from textblob import TextBlob  # imported lazily: only the single-review page uses it
        return TextBlob(str(text)).sentiment.polarity

    @staticmethod
    def _label_from_compound(compound):
        if compound >= 0.05:
            return "positive"
        if compound <= -0.05:
            return "negative"
        return "neutral"

    # ---------- prediction ----------

    def predict(self, texts):
        """Predict many reviews at once.

        Returns a list of dicts: {label, confidence, cleaned}
        """
        texts = ["" if t is None else str(t) for t in texts]
        cleaned = [clean_text(t) for t in texts]

        if self.pipeline is not None:
            probas = self.pipeline.predict_proba(cleaned)
            classes = list(self.pipeline.classes_)
            best = np.argmax(probas, axis=1)
            return [
                {"label": classes[i], "confidence": float(probas[row, i]), "cleaned": cleaned[row]}
                for row, i in enumerate(best)
            ]

        results = []
        for raw, clean in zip(texts, cleaned):
            compound = self.vader_score(raw)
            results.append({
                "label": self._label_from_compound(compound),
                "confidence": min(0.5 + abs(compound) / 2, 0.99),
                "cleaned": clean,
            })
        return results

    def predict_one(self, text):
        """Full analysis of one review for the 'Analyse a review' page."""
        result = self.predict([text])[0]
        result["vader"] = round(self.vader_score(text), 2)
        result["textblob"] = round(self.textblob_score(text), 2)
        return result

    def word_polarity(self, word):
        """'positive', 'negative' or None for highlighting key words."""
        word = word.lower()
        if word in RESTAURANT_NEGATIVE:
            return "negative"
        if word in RESTAURANT_POSITIVE:
            return "positive"
        score = self.vader.lexicon.get(word)
        if score is None:
            return None
        if score >= 1.0:
            return "positive"
        if score <= -1.0:
            return "negative"
        return None
