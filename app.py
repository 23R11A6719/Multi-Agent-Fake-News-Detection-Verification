import base64
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, url_for

from agents.pipeline import VERDICT_MISLEADING, run_verification_pipeline

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def _is_allowed_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS


@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        active_tab="text",
        submitted_text="",
        image_preview_uri=None,
        result=None,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return redirect(url_for("home"))

    mode = request.form.get("mode", "text").strip().lower()
    if mode not in ("text", "image"):
        mode = "text"

    if mode == "image":
        uploaded_file = request.files.get("news_image")
        if not uploaded_file or not uploaded_file.filename:
            result = {
                "verdict": VERDICT_MISLEADING,
                "badge_class": "verdict-misleading",
                "confidence": 0.0,
                "explanation": "Please select an image file (PNG, JPG, WEBP, GIF, or BMP) to verify.",
                "detection_risk_score": 0.0,
                "agent_trace": [],
                "verified_sources": [],
                "extracted_claims": [],
                "extracted_text": "",
                "error_message": "No image file selected.",
            }
            return render_template(
                "index.html",
                active_tab="image",
                submitted_text="",
                image_preview_uri=None,
                result=result,
            )

        if not _is_allowed_image(uploaded_file.filename):
            result = {
                "verdict": VERDICT_MISLEADING,
                "badge_class": "verdict-misleading",
                "confidence": 0.0,
                "explanation": "Unsupported image format. Please upload PNG, JPG, JPEG, WEBP, GIF, or BMP.",
                "detection_risk_score": 0.0,
                "agent_trace": [],
                "verified_sources": [],
                "extracted_claims": [],
                "extracted_text": "",
                "error_message": "Unsupported image extension.",
            }
            return render_template(
                "index.html",
                active_tab="image",
                submitted_text="",
                image_preview_uri=None,
                result=result,
            )

        image_bytes = uploaded_file.read()
        mime_type = uploaded_file.mimetype or "image/jpeg"
        encoded_img = base64.b64encode(image_bytes).decode("ascii")
        image_preview_uri = f"data:{mime_type};base64,{encoded_img}"

        result = run_verification_pipeline(
            input_type="image",
            image_bytes=image_bytes,
            image_mime=mime_type,
        )
        return render_template(
            "index.html",
            active_tab="image",
            submitted_text="",
            image_preview_uri=image_preview_uri,
            result=result,
        )

    raw_text = request.form.get("message", "")
    result = run_verification_pipeline(input_type="text", raw_text=raw_text)
    return render_template(
        "index.html",
        active_tab="text",
        submitted_text=raw_text,
        image_preview_uri=None,
        result=result,
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "system": "Multi-Agent Verification Engine"})


if __name__ == "__main__":
    print("Starting Multi-Agent Fake News Detection and Verification System at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
