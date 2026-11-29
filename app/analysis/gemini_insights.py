"""
Optional Gemini API: turn upload-specific stats into tailored recommendations.

Set GEMINI_API_KEY in the environment. If missing or the API fails, rule-based
recommendations from themes.py are used instead.
"""

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)


def _normalize_items(items):
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = str(
            item.get("title") or item.get("headline") or item.get("name") or ""
        ).strip()
        body = str(
            item.get("text") or item.get("body") or item.get("description") or ""
        ).strip()
        if title and body:
            out.append({"title": title[:120], "text": body[:800]})
    return out[:3] if out else None


def _parse_recommendations(raw_text):
    """Extract a JSON array of {title, text} from the model response."""
    text = (raw_text or "").strip()
    if not text:
        return None

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    # Whole payload is JSON (common with response_mime_type=application/json)
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return _normalize_items(data)
        if isinstance(data, dict):
            for key in ("recommendations", "items", "actions", "suggestions"):
                if isinstance(data.get(key), list):
                    return _normalize_items(data[key])
    except json.JSONDecodeError:
        pass

    # Find any JSON array in the text (model sometimes adds a short intro line)
    start = text.find("[")
    while start != -1:
        try:
            data, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(data, list):
                parsed = _normalize_items(data)
                if parsed:
                    return parsed
        except json.JSONDecodeError:
            pass
        start = text.find("[", start + 1)

    return None


def _normalize_model_name(model_name):
    return (model_name or "gemini-3.8-flash").strip().removeprefix("models/")


def _call_gemini_rest(prompt, api_key, model_name):
    model_name = _normalize_model_name(model_name)
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model_name, safe='')}:generateContent"
        f"?key={urllib.parse.quote(api_key, safe='')}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 2048,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body).get("error", {}).get("message", body)
        except json.JSONDecodeError:
            detail = body[:300]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    candidates = data.get("candidates") or []
    if not candidates:
        block = (data.get("promptFeedback") or {}).get("blockReason")
        raise RuntimeError(block or "Gemini returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts).strip()


def _build_prompt(snapshot):
    themes = snapshot.get("themes") or []
    theme_lines = ", ".join(
        f"{t['name']} ({t['pct']}% of negative reviews, {t['count']} mentions)"
        for t in themes[:6]
        if t.get("count")
    ) or "No clear themes detected"

    strengths = snapshot.get("strengths") or []
    strength_lines = ", ".join(f"{s['name']} ({s['pct']}% of positive)" for s in strengths) or "None listed"

    neg_samples = snapshot.get("examples_negative") or []
    pos_samples = snapshot.get("examples_positive") or []
    neg_words = ", ".join(w["word"] for w in (snapshot.get("words_negative") or [])[:12])
    pos_words = ", ".join(w["word"] for w in (snapshot.get("words_positive") or [])[:12])

    pct = snapshot.get("pct") or {}
    counts = snapshot.get("counts") or {}

    return f"""You advise restaurant owners based on review analysis. Use ONLY the facts below.

File: {snapshot.get("filename", "upload")}
Reviews analysed: {snapshot.get("analysed", 0)}
Sentiment: {pct.get("positive", 0)}% positive ({counts.get("positive", 0)}), \
{pct.get("neutral", 0)}% neutral ({counts.get("neutral", 0)}), \
{pct.get("negative", 0)}% negative ({counts.get("negative", 0)})
Average star rating: {snapshot.get("avg_rating")}

Complaint themes: {theme_lines}
Positive strengths: {strength_lines}
Negative words: {neg_words or "n/a"}
Positive words: {pos_words or "n/a"}

Negative review examples:
{chr(10).join(f'- "{e.get("text", "")[:220]}"' for e in neg_samples[:5]) or "- none"}

Positive review examples:
{chr(10).join(f'- "{e.get("text", "")[:220]}"' for e in pos_samples[:5]) or "- none"}

Return JSON only: an array of exactly 3 objects with keys "title" and "text".
Example shape: [{{"title":"...","text":"..."}},{{"title":"...","text":"..."}},{{"title":"...","text":"..."}}]
"""


def _friendly_error(exc):
    msg = str(exc)
    if "429" in msg or "spending cap" in msg.lower() or "Too Many Requests" in msg:
        return (
            "Gemini quota exceeded (monthly spend cap or rate limit). "
            "Open https://ai.studio/spend to raise the cap or wait, then try a new upload."
        )
    if "404" in msg and "model" in msg.lower():
        return f"Gemini model not found. Set GEMINI_MODEL=gemini-3.8-flash in .env. ({msg[:120]})"
    if "API_KEY_IP_ADDRESS_BLOCKED" in msg or "IP address restriction" in msg:
        return (
            "Gemini blocked this request: your API key is restricted to certain IP addresses. "
            "In Google Cloud / AI Studio, edit the key and set Application restrictions to None, "
            "or add your current IP."
        )
    if "API_KEY_INVALID" in msg or "API key not valid" in msg.lower():
        return "Gemini API key is invalid. Create a new key at aistudio.google.com/apikey (usually starts with AIza)."
    if "403" in msg and "PERMISSION_DENIED" in msg:
        return "Gemini permission denied. Check that the Generative Language API is enabled for this key."
    return f"Gemini request failed: {msg[:200]}"


def generate_recommendations(snapshot, api_key, model_name):
    """
    Call Gemini. Returns (recommendations_list, source, error_message).
    source is 'gemini' on success, else None.
    """
    if not api_key:
        return None, None, "GEMINI_API_KEY is not set (add it to .env and restart the app)."

    try:
        raw = _call_gemini_rest(_build_prompt(snapshot), api_key, model_name)
        parsed = _parse_recommendations(raw)
        if parsed:
            return parsed, "gemini", None

        preview = (raw[:240] + "…") if len(raw) > 240 else raw
        log.warning("Gemini parse failed. Raw preview: %s", preview or "(empty)")
        if not raw:
            return None, None, "Gemini returned an empty response (try again or change GEMINI_MODEL)."
        return (
            None,
            None,
            "Gemini answered but not in the expected JSON format. Check GEMINI_MODEL in .env (e.g. gemini-3.8-flash).",
        )
    except Exception as exc:
        log.exception("Gemini recommendation request failed.")
        return None, None, _friendly_error(exc)
