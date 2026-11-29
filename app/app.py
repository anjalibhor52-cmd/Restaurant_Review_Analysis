"""
ReviewLens: Restaurant Rating and Review Analysis
Flask web application.

Run locally:   python app.py            (then open http://127.0.0.1:5000)
Run in Docker: see README.md
"""

import json
import logging
import re
import time
import uuid
from pathlib import Path

from flask import (Flask, abort, jsonify, make_response, redirect, render_template,
                   request, url_for)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from analysis.file_io import UploadError, allowed_file, guess_columns, read_table
from analysis.predictor import SentimentPredictor
from analysis.report import build_report
from analysis.themes import find_themes
from config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("reviewlens")
for noisy in ("weasyprint", "fontTools"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

app = Flask(__name__)
app.config.from_object(Config)
Config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
Config.REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

predictor = SentimentPredictor(Config.MODEL_PATH)

ID_RE = re.compile(r"^[0-9a-f]{32}$")

EXAMPLES = {
    "Happy customer": "Loved the paneer tikka and the biryani was full of flavour. Staff were friendly and the food came quickly. Great value for money!",
    "Late delivery": "Ordered for dinner and it arrived an hour late. The food was cold, the packaging had leaked and one item was missing.",
    "Mixed review": "The food was great but the service was really slow and our order came cold.",
}


# ---------- helpers ----------

@app.template_filter("thousands")
def thousands(value):
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return value


@app.context_processor
def inject_globals():
    return {"demo_mode": predictor.demo_mode, "model_name": predictor.model_name}


def cleanup_old_files():
    """Delete uploads and reports that are older than their allowed age."""
    now = time.time()
    for folder, max_age in ((Config.UPLOAD_FOLDER, Config.UPLOAD_MAX_AGE_SECONDS),
                            (Config.REPORT_FOLDER, Config.REPORT_MAX_AGE_SECONDS)):
        for path in folder.glob("*"):
            if path.name.startswith("."):
                continue
            try:
                if now - path.stat().st_mtime > max_age:
                    path.unlink()
            except OSError:
                pass


def upload_paths(upload_id):
    if not ID_RE.match(upload_id):
        abort(404)
    meta_path = Config.UPLOAD_FOLDER / f"{upload_id}.json"
    if not meta_path.exists():
        return None, None
    meta = json.loads(meta_path.read_text())
    data_path = Config.UPLOAD_FOLDER / f"{upload_id}.{meta['ext']}"
    if not data_path.exists():
        return None, None
    return data_path, meta


def delete_upload(upload_id):
    for path in Config.UPLOAD_FOLDER.glob(f"{upload_id}.*"):
        path.unlink(missing_ok=True)


def load_report(report_id):
    if not ID_RE.match(report_id):
        abort(404)
    path = Config.REPORT_FOLDER / f"{report_id}.json"
    if not path.exists():
        abort(404)
    return json.loads(path.read_text())


def highlight(text):
    """Split a review into pieces and mark positive / negative words."""
    pieces = []
    for part in re.findall(r"[A-Za-z']+|[^A-Za-z']+", text):
        kind = predictor.word_polarity(part) if part[0].isalpha() else None
        pieces.append({"text": part, "kind": kind})
    return pieces


def render_upload(error=None, status=200):
    return render_template("upload.html", error=error, max_mb=Config.MAX_CONTENT_LENGTH // (1024 * 1024),
                           max_reviews=Config.MAX_REVIEWS), status


# ---------- pages ----------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyse", methods=["GET", "POST"])
def analyse():
    text = ""
    result = None
    error = None
    if request.method == "POST":
        text = request.form.get("review", "").strip()
        if len(text) < 3:
            error = "Type or paste a review of at least a few words."
        else:
            result = predictor.predict_one(text)
            result["themes"] = find_themes(text)
            result["highlight"] = highlight(text)
            result["confidence_pct"] = round(100 * result["confidence"])
    return render_template("analyse.html", text=text, result=result, error=error, examples=EXAMPLES)


@app.route("/upload", methods=["GET"])
def upload():
    return render_upload()


@app.route("/upload", methods=["POST"])
def upload_file():
    cleanup_old_files()
    file = request.files.get("file")
    if file is None or file.filename == "":
        return render_upload("Choose a CSV or Excel file to upload.", 400)
    if not allowed_file(file.filename):
        return render_upload("This file type isn't supported. Upload a .csv or .xlsx file.", 400)

    upload_id = uuid.uuid4().hex
    original_name = secure_filename(file.filename) or "reviews.csv"
    ext = original_name.rsplit(".", 1)[1].lower()
    data_path = Config.UPLOAD_FOLDER / f"{upload_id}.{ext}"
    file.save(data_path)

    try:
        df = read_table(data_path)
    except UploadError as exc:
        delete_upload(upload_id)
        return render_upload(str(exc), 400)

    (Config.UPLOAD_FOLDER / f"{upload_id}.json").write_text(
        json.dumps({"filename": original_name, "ext": ext})
    )

    mapping = guess_columns(df)
    preview = [
        [("" if v is None or str(v) == "nan" else str(v))[:80] for v in row]
        for row in df.head(3).itertuples(index=False)
    ]
    empty_text = int((df[mapping["text"]].fillna("").str.strip().str.len() < 3).sum())

    return render_template(
        "map_columns.html",
        upload_id=upload_id,
        filename=original_name,
        size_kb=max(1, round(data_path.stat().st_size / 1024)),
        rows=len(df),
        columns=list(df.columns),
        mapping=mapping,
        preview=preview,
        empty_text=empty_text,
        max_reviews=Config.MAX_REVIEWS,
    )


@app.route("/upload/<upload_id>/report", methods=["POST"])
def create_report(upload_id):
    data_path, meta = upload_paths(upload_id)
    if data_path is None:
        return render_upload("That upload has expired. Upload the file again.", 410)

    try:
        df = read_table(data_path)
    except UploadError as exc:
        delete_upload(upload_id)
        return render_upload(str(exc), 400)

    columns = set(df.columns)
    mapping = {}
    for key in ("text", "rating", "date", "branch"):
        value = request.form.get(key) or None
        mapping[key] = value if value in columns else None
    if mapping["text"] is None:
        abort(400)

    try:
        report, skipped = build_report(df, mapping, predictor, meta["filename"], Config.MAX_REVIEWS)
    finally:
        delete_upload(upload_id)   # the user's file is never kept

    if report is None:
        return render_upload(
            f"The column “{mapping['text']}” has no review text. Upload the file again and pick the column with the reviews.",
            400,
        )

    report_id = uuid.uuid4().hex
    (Config.REPORT_FOLDER / f"{report_id}.json").write_text(json.dumps(report))
    log.info("Report %s: %d reviews analysed", report_id, report["analysed"])
    return redirect(url_for("view_report", report_id=report_id))


@app.route("/report/<report_id>")
def view_report(report_id):
    report = load_report(report_id)
    return render_template("report.html", report=report, report_id=report_id)


@app.route("/report/<report_id>/pdf")
def report_pdf(report_id):
    report = load_report(report_id)
    html = render_template("report_pdf.html", report=report, printable=False)
    try:
        from weasyprint import HTML
    except Exception:  # WeasyPrint needs system libraries; Docker has them, some laptops don't
        log.warning("WeasyPrint not available, sending printable HTML instead.")
        return render_template("report_pdf.html", report=report, printable=True)

    pdf = HTML(string=html, base_url=request.root_url).write_pdf()
    response = make_response(pdf)
    response.headers["Content-Type"] = "application/pdf"
    stem = Path(report["filename"]).stem
    response.headers["Content-Disposition"] = f'attachment; filename="{stem}_review_report.pdf"'
    return response


@app.route("/insights")
def insights():
    metrics = json.loads(Config.METRICS_PATH.read_text()) if Config.METRICS_PATH.exists() else None
    clusters = json.loads(Config.CLUSTERS_PATH.read_text()) if Config.CLUSTERS_PATH.exists() else None
    charts = [
        ("rating_distribution.png", "Rating distribution", "How ratings are spread across restaurants"),
        ("rating_by_location.png", "Rating by location", "Average rating in the 15 busiest Bangalore areas"),
        ("rating_by_cuisine.png", "Rating by cuisine", "Average rating of the most common cuisines"),
        ("cost_vs_rating.png", "Cost vs rating", "Does a higher cost for two mean a better rating?"),
        ("online_booking.png", "Online order and table booking", "Rating for restaurants with and without each service"),
        ("wordcloud_positive.png", "Words in positive reviews", "Most frequent words in 4–5 star reviews"),
        ("wordcloud_negative.png", "Words in negative reviews", "Most frequent words in 1–2 star reviews"),
        ("model_comparison.png", "Model comparison", "Accuracy and macro F1 of the four classifiers"),
        ("confusion_matrix.png", "Confusion matrix", "Where the best model confuses classes"),
        ("kmeans_elbow.png", "K-Means elbow chart", "Choosing the number of restaurant clusters"),
    ]
    charts = [c for c in charts if (Config.EDA_DIR / c[0]).exists()]
    return render_template("insights.html", metrics=metrics, clusters=clusters, charts=charts)


# ---------- JSON API (useful for testing and for a future mobile app) ----------

@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if len(text) < 3:
        return jsonify({"error": "Send JSON like {\"text\": \"your review\"}"}), 400
    result = predictor.predict_one(text)
    return jsonify({
        "label": result["label"],
        "confidence": round(result["confidence"], 3),
        "vader": result["vader"],
        "textblob": result["textblob"],
        "themes": find_themes(text),
        "model": predictor.model_name,
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": predictor.model_name, "demo_mode": predictor.demo_mode})


# ---------- errors ----------

@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return render_upload(
        f"This file is larger than {Config.MAX_CONTENT_LENGTH // (1024 * 1024)} MB. "
        "Split it into smaller files or remove columns you don't need.", 413)


@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", title="Page not found",
                           message="This page doesn't exist, or the report has expired. Reports are kept for 24 hours."), 404


@app.errorhandler(400)
def bad_request(_):
    return render_template("error.html", title="Something is missing",
                           message="The form was incomplete. Go back and choose the column that holds the review text."), 400


@app.errorhandler(500)
def server_error(_):
    return render_template("error.html", title="Something went wrong",
                           message="The analysis stopped unexpectedly. Try again, and if it keeps happening, check the file opens correctly in Excel."), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
