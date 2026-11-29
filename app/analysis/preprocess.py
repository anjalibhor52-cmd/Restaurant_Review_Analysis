"""
Text preprocessing for the sentiment model at inference time.

IMPORTANT: cleaning must match how the saved model was trained (same steps below).

Steps (same as slide 7 of the presentation):
    1. Lowercasing
    2. Remove URLs, punctuation, numbers and stop words
    3. Tokenization
    4. Lemmatization
    (5. TF-IDF vectorization happens inside the saved model pipeline)
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

NLTK_PACKAGES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "vader_lexicon": "sentiment/vader_lexicon.zip",
}


def ensure_nltk_data():
    """Download the NLTK files we need, only if they are missing."""
    for package, path in NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk_data()

# Negation words carry sentiment ("not good"), so we keep them.
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "without"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS

_lemmatizer = WordNetLemmatizer()

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NOT_RE = re.compile(r"n't\b")
_NON_LETTER_RE = re.compile(r"[^a-z\s]")
_SPACES_RE = re.compile(r"\s+")
_ZOMATO_PREFIX_RE = re.compile(r"^\s*rated\s*", re.IGNORECASE)

MAX_REVIEW_CHARS = 5000


def basic_clean(text):
    """Lowercase and strip everything that is not a letter. Keeps word order."""
    if text is None:
        return ""
    text = str(text)[:MAX_REVIEW_CHARS]
    text = _ZOMATO_PREFIX_RE.sub("", text)
    text = text.lower()
    text = text.replace("\\n", " ").replace("\n", " ")
    text = _URL_RE.sub(" ", text)
    text = _NOT_RE.sub(" not", text)          # "didn't" -> "did not"
    text = text.replace("'", "")
    text = _NON_LETTER_RE.sub(" ", text)      # punctuation, digits, emoji, broken characters
    return _SPACES_RE.sub(" ", text).strip()


def tokenize(text):
    """Split cleaned text into word tokens."""
    return text.split()


def lemmatize(tokens):
    """Reduce words to their base form: 'dishes' -> 'dish', 'waited' -> 'wait'."""
    out = []
    for tok in tokens:
        lemma = _lemmatizer.lemmatize(tok)            # noun form
        lemma = _lemmatizer.lemmatize(lemma, pos="v")  # then verb form
        out.append(lemma)
    return out


def clean_tokens(text):
    """Full pipeline, returning a list of tokens."""
    tokens = tokenize(basic_clean(text))
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return lemmatize(tokens)


def clean_text(text):
    """Full pipeline, returning one string. This is what the model receives.

    Example:
        "The food was GREAT but service was slow!"  ->  "food great service slow"
    """
    return " ".join(clean_tokens(text))
