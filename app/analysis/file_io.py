"""
Reading the files users upload and guessing which column is which.
"""

import re

import pandas as pd

ALLOWED_EXTENSIONS = {"csv", "xlsx"}


class UploadError(Exception):
    """A problem with the uploaded file that we can explain to the user."""


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def read_table(path):
    """Read a CSV or Excel file into a DataFrame of strings."""
    path = str(path)
    try:
        if path.lower().endswith(".xlsx"):
            df = pd.read_excel(path, dtype=str, engine="openpyxl")
        else:
            df = None
            for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    df = pd.read_csv(path, dtype=str, encoding=encoding, sep=None, engine="python")
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise UploadError("We couldn't read the text in this file. Save it as UTF-8 CSV and try again.")
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError(
            "We couldn't open this file. Check it is a real CSV or Excel (.xlsx) file, not renamed from another format."
        ) from exc

    df.columns = [str(c).strip() or f"Column {i + 1}" for i, c in enumerate(df.columns)]
    df = df.dropna(how="all")
    if df.empty or len(df.columns) == 0:
        raise UploadError("This file has no rows. Add at least one review and upload it again.")
    return df


# ---------- guessing columns ----------

TEXT_HINTS = ["review", "comment", "feedback", "text", "description", "remark", "opinion", "message"]
RATING_HINTS = ["rating", "rate", "star", "score"]
DATE_HINTS = ["date", "time", "created", "posted", "day"]
BRANCH_HINTS = ["branch", "outlet", "location", "city", "area", "store", "restaurant"]


def _match(columns, hints):
    lowered = {c: c.lower() for c in columns}
    for hint in hints:
        for col, low in lowered.items():
            if hint in low:
                return col
    return None


def guess_columns(df):
    """Return a best-guess mapping: {'text': col, 'rating': col|None, 'date': col|None, 'branch': col|None}."""
    columns = list(df.columns)
    rating = _match(columns, RATING_HINTS)
    date = _match([c for c in columns if c != rating], DATE_HINTS)
    looks_like_text = {c for c in columns if any(h in c.lower() for h in TEXT_HINTS)}
    branch = _match([c for c in columns if c not in (rating, date) and c not in looks_like_text], BRANCH_HINTS)
    text = _match([c for c in columns if c not in (rating, date, branch)], TEXT_HINTS)

    if text is None:  # fall back to the column with the longest average text
        candidates = [c for c in columns if c not in (rating, date, branch)] or columns
        lengths = {c: df[c].fillna("").astype(str).str.len().mean() for c in candidates}
        text = max(lengths, key=lengths.get)

    return {"text": text, "rating": rating, "date": date, "branch": branch}


# ---------- cleaning optional columns ----------

_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)")


def parse_rating(series):
    """'4', '4.0', '4/5', 'Rated 4.0' -> 4.0. Anything outside 0-5 becomes empty."""
    numbers = series.fillna("").astype(str).str.extract(_NUMBER_RE, expand=False)
    values = pd.to_numeric(numbers, errors="coerce")
    return values.where((values >= 0) & (values <= 5))


def parse_dates(series):
    return pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=False)
