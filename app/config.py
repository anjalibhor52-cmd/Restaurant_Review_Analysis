"""App settings. Change values here or override them with environment variables."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent


def _load_dotenv(path):
    """Load project .env into os.environ (does not override variables already set)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "change-this-secret-key-in-production")

    MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "models" / "sentiment_model.joblib"))
    METRICS_PATH = BASE_DIR / "models" / "metrics.json"
    CLUSTERS_PATH = BASE_DIR / "models" / "clusters.json"
    EDA_DIR = BASE_DIR / "static" / "images" / "eda"

    UPLOAD_FOLDER = Path(os.environ.get("UPLOAD_FOLDER", BASE_DIR / "uploads"))
    REPORT_FOLDER = Path(os.environ.get("REPORT_FOLDER", BASE_DIR / "reports"))

    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_MB", 10)) * 1024 * 1024   # 10 MB
    MAX_REVIEWS = int(os.environ.get("MAX_REVIEWS", 20000))

    # Uploaded files are deleted right after analysis. These are safety nets
    # for files left behind (for example if a user never finishes step 2).
    UPLOAD_MAX_AGE_SECONDS = 60 * 60            # 1 hour
    REPORT_MAX_AGE_SECONDS = 24 * 60 * 60       # 24 hours

    # Optional: Gemini generates "What to fix first" from each upload (see analysis/gemini_insights.py)
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
