import json
import logging
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "plants.json"
MODEL_PATH = BASE_DIR / "mango_disease_model_v2(updated).keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names_Mango.json"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
SUPPORTED_LANGUAGES = {"en", "hi"}
LOW_CONFIDENCE_THRESHOLD = 55.0
MAX_UPLOAD_MB = 10

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ---------------------------------------------------------------------------
# Load Model & Disease Metadata
# ---------------------------------------------------------------------------
with open(DATA_PATH, "r", encoding="utf-8") as f:
    MANGO_CONFIG = json.load(f)["mango"]

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

def load_compatible_model(model_path: Path) -> tf.keras.Model:
    """Load Keras 3.14+ `.keras` models on older Keras builds that lack `quantization_config`."""
    dense_cls = tf.keras.layers.Dense
    orig_init = dense_cls.__init__

    def _compat_dense_init(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        return orig_init(self, *args, **kwargs)

    dense_cls.__init__ = _compat_dense_init
    try:
        return tf.keras.models.load_model(str(model_path), compile=False)
    finally:
        dense_cls.__init__ = orig_init


MODEL = load_compatible_model(MODEL_PATH)
DISEASES = MANGO_CONFIG.get("diseases", {})
NON_MANGO_CLASS = MANGO_CONFIG.get("non_plant_class", "Non_Mango")
INPUT_SIZE = tuple(MANGO_CONFIG.get("input_size", [224, 224]))

logger.info("Loaded Mango model (%d classes) from %s", len(CLASS_NAMES), MODEL_PATH.name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_language(raw_lang: str | None) -> str:
    if raw_lang and raw_lang.lower() in SUPPORTED_LANGUAGES:
        return raw_lang.lower()
    return "en"


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def localize_field(entry: dict, key: str, lang: str, fallback: str = "") -> str:
    value = entry.get(key, {})
    if isinstance(value, dict):
        return value.get(lang) or value.get("en") or fallback
    return str(value) if value else fallback


def preprocess_image(file_storage) -> np.ndarray:
    """Open, auto-orient, convert to RGB, resize, and batch an uploaded image."""
    img = Image.open(file_storage.stream)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    # The trained Keras model includes a Rescaling(1/255.0) layer internally,
    # so pixel values stay in [0, 255] float32.
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "error": f"Image is too large. Maximum allowed size is {MAX_UPLOAD_MB} MB."
    }), 413


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(500)
def internal_error(_error):
    return jsonify({"error": "An unexpected server error occurred."}), 500


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("Mango_leaves.html")


@app.route("/favicon.ico")
def favicon():
    mango_svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
        "<defs><linearGradient id='m' x1='0%' y1='0%' x2='100%' y2='100%'>"
        "<stop offset='0%' stop-color='#facc15'/>"
        "<stop offset='55%' stop-color='#f97316'/>"
        "<stop offset='100%' stop-color='#ea580c'/>"
        "</linearGradient></defs>"
        "<path d='M32 14 C32 8 36 5 41 4' stroke='#713f12' stroke-width='3.5' stroke-linecap='round' fill='none'/>"
        "<path d='M34 11 C42 6 52 9 54 16 C47 19 39 17 34 11 Z' fill='#22c55e'/>"
        "<path d='M32 15 C45 14 55 24 53 39 C51 52 40 60 28 59 C17 58 10 49 11 37 C12 24 21 16 32 15 Z' fill='url(#m)'/>"
        "<path d='M23 26 C19 32 18 39 21 45' stroke='#fef08a' stroke-width='3' stroke-linecap='round' fill='none' opacity='0.55'/>"
        "</svg>"
    )
    return Response(mango_svg, mimetype="image/svg+xml")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": MODEL_PATH.name,
        "classes": len(CLASS_NAMES),
    })


@app.route("/api/diseases", methods=["GET"])
def list_diseases():
    lang = get_language(request.args.get("language"))
    items = []
    for disease_key, info in DISEASES.items():
        if disease_key == NON_MANGO_CLASS:
            continue
        items.append({
            "id": disease_key,
            "name": localize_field(info, "name", lang, disease_key),
            "severity": info.get("severity", "unknown"),
            "symptoms": localize_field(info, "symptoms", lang),
            "remedy": localize_field(info, "remedy", lang),
        })

    return jsonify({
        "language": lang,
        "plant": localize_field(MANGO_CONFIG, "name", lang, "Mango"),
        "scientific_name": MANGO_CONFIG.get("scientific_name", "Mangifera indica"),
        "diseases": items,
    })


@app.route("/predict", methods=["POST"])
def predict():
    lang = get_language(request.form.get("language"))

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Please select an image."}), 400

    file = request.files["file"]
    if not file or not file.filename or file.filename.strip() == "":
        return jsonify({"error": "Empty filename. Please choose a valid image."}), 400

    if not is_allowed_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        }), 400

    try:
        img_array = preprocess_image(file)
    except UnidentifiedImageError:
        return jsonify({"error": "The uploaded file is not a valid or readable image."}), 400
    except Exception:
        logger.exception("Image preprocessing failed")
        return jsonify({"error": "Failed to process the uploaded image."}), 400

    try:
        raw_prediction = MODEL.predict(img_array, verbose=0)[0]
    except Exception:
        logger.exception("Model inference failed")
        return jsonify({"error": "Model prediction failed. Please try again."}), 500

    predicted_index = int(np.argmax(raw_prediction))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = round(float(raw_prediction[predicted_index]) * 100.0, 2)

    top_indices = np.argsort(raw_prediction)[::-1][:3]
    top_predictions = []
    for idx in top_indices:
        cls_name = CLASS_NAMES[int(idx)]
        cls_info = DISEASES.get(cls_name, {})
        top_predictions.append({
            "disease": cls_name,
            "label": localize_field(cls_info, "name", lang, cls_name),
            "confidence": round(float(raw_prediction[int(idx)]) * 100.0, 2),
        })

    info = DISEASES.get(predicted_class, {})
    is_non_plant = predicted_class == NON_MANGO_CLASS
    low_confidence = (not is_non_plant) and (confidence < LOW_CONFIDENCE_THRESHOLD)

    default_remedy = (
        "Consult a local agricultural extension officer for tailored treatment advice."
        if lang == "en"
        else "सटीक उपचार सलाह के लिए स्थानीय कृषि विशेषज्ञ से संपर्क करें।"
    )
    remedy = localize_field(info, "remedy", lang, default_remedy)
    symptoms = localize_field(info, "symptoms", lang)
    label = localize_field(info, "name", lang, predicted_class)
    severity = info.get("severity", "unknown")

    payload = {
        "disease": predicted_class,
        "disease_label": label,
        "confidence": confidence,
        "severity": severity,
        "symptoms": symptoms,
        "remedy": remedy,
        "is_non_plant": is_non_plant,
        "low_confidence": low_confidence,
        "top_predictions": top_predictions,
    }

    if is_non_plant:
        payload["message"] = remedy

    if low_confidence:
        payload["warning"] = (
            "Confidence is low. Please retake a clear, well-lit close-up photo of a single mango leaf."
            if lang == "en"
            else "विश्वास स्तर कम है। कृपया एक ही आम के पत्ते की साफ और अच्छी रोशनी वाली तस्वीर दोबारा अपलोड करें।"
        )

    return jsonify(payload)


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=debug_mode)
