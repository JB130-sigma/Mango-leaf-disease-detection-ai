import json
from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

try:
    import spaces
except ImportError:
    class _SpacesStub:
        @staticmethod
        def GPU(fn):
            return fn

    spaces = _SpacesStub()

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "plants.json"
MODEL_PATH = BASE_DIR / "mango_disease_model_v2(updated).keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names_Mango.json"

LOW_CONFIDENCE_THRESHOLD = 55.0

with open(DATA_PATH, "r", encoding="utf-8") as f:
    MANGO_CONFIG = json.load(f)["mango"]

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

DISEASES = MANGO_CONFIG.get("diseases", {})
NON_MANGO_CLASS = MANGO_CONFIG.get("non_plant_class", "Non_Mango")
INPUT_SIZE = tuple(MANGO_CONFIG.get("input_size", [224, 224]))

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


def localize_field(entry: dict, key: str, lang: str, fallback: str = "") -> str:
    value = entry.get(key, {})
    if isinstance(value, dict):
        return value.get(lang) or value.get("en") or fallback
    return str(value) if value else fallback


def build_guide_markdown(lang: str) -> str:
    if lang == "hi":
        lines = [
            "| रोग / स्थिति | गंभीरता | लक्षण | उपचार |",
            "| --- | --- | --- | --- |",
        ]
    else:
        lines = [
            "| Condition | Severity | Symptoms | Remedy |",
            "| --- | --- | --- | --- |",
        ]

    for disease_key, info in DISEASES.items():
        if disease_key == NON_MANGO_CLASS:
            continue
        name = localize_field(info, "name", lang, disease_key)
        severity = info.get("severity", "unknown").upper()
        symptoms = localize_field(info, "symptoms", lang).replace("|", "/")
        remedy = localize_field(info, "remedy", lang).replace("|", "/")
        lines.append(f"| **{name}** | `{severity}` | {symptoms} | {remedy} |")

    return "\n".join(lines)


@spaces.GPU
def predict_mango_leaf(image: Image.Image | None, language_label: str):
    lang = "hi" if language_label.startswith("हिन्दी") else "en"

    if image is None:
        msg = (
            "कृपया पहले आम के पत्ते की तस्वीर अपलोड करें।"
            if lang == "hi"
            else "Please upload a mango leaf image first."
        )
        return {}, f"⚠️ {msg}"

    img = ImageOps.exif_transpose(image).convert("RGB")
    img = img.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    # The trained Keras model includes a Rescaling(1/255.0) layer internally,
    # so pixel values stay in [0, 255] float32.
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)

    raw_prediction = MODEL.predict(arr, verbose=0)[0]
    predicted_index = int(np.argmax(raw_prediction))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(raw_prediction[predicted_index]) * 100.0

    # Top-3 label dictionary for gr.Label
    top_indices = np.argsort(raw_prediction)[::-1][:3]
    confidences = {}
    for idx in top_indices:
        cls_name = CLASS_NAMES[int(idx)]
        cls_info = DISEASES.get(cls_name, {})
        label = localize_field(cls_info, "name", lang, cls_name)
        confidences[label] = float(raw_prediction[int(idx)])

    info = DISEASES.get(predicted_class, {})
    disease_label = localize_field(info, "name", lang, predicted_class)
    severity = info.get("severity", "unknown").upper()
    symptoms = localize_field(info, "symptoms", lang)
    remedy = localize_field(info, "remedy", lang)
    is_non_plant = predicted_class == NON_MANGO_CLASS
    low_confidence = (not is_non_plant) and (confidence < LOW_CONFIDENCE_THRESHOLD)

    if lang == "hi":
        parts = [f"## {disease_label}", f"**विश्वास स्तर:** `{confidence:.2f}%`"]
        if not is_non_plant:
            parts.append(f"**गंभीरता:** `{severity}`")
        if low_confidence:
            parts.append(
                "> ⚠️ **विश्वास स्तर कम है।** कृपया एक ही आम के पत्ते की साफ और अच्छी रोशनी वाली तस्वीर दोबारा अपलोड करें।"
            )
        if symptoms:
            parts.append(f"**लक्षण:** {symptoms}")
        if remedy:
            parts.append(f"**उपचार:** {remedy}")
    else:
        parts = [f"## {disease_label}", f"**Confidence:** `{confidence:.2f}%`"]
        if not is_non_plant:
            parts.append(f"**Severity:** `{severity}`")
        if low_confidence:
            parts.append(
                "> ⚠️ **Low confidence.** Please retake a clear, well-lit close-up photo of a single mango leaf."
            )
        if symptoms:
            parts.append(f"**Symptoms:** {symptoms}")
        if remedy:
            parts.append(f"**Remedy:** {remedy}")

    return confidences, "\n\n".join(parts)


with gr.Blocks(title="Mango Disease Detection AI") as demo:
    gr.Markdown(
        "# 🥭 Mango Disease Detection AI\n"
        "Detect **8 mango leaf conditions** (plus `Non_Mango` rejection) with "
        "confidence scores, symptoms, severity, and remedies in **English & Hindi**."
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil",
                label="Upload or Capture a Mango Leaf Image",
                sources=["upload", "webcam", "clipboard"],
            )
            language_input = gr.Radio(
                choices=["English", "हिन्दी (Hindi)"],
                value="English",
                label="Language / भाषा",
            )
            predict_btn = gr.Button("🔍 Predict Disease", variant="primary")
            gr.Markdown(
                "ℹ️ *For best accuracy, upload a clear, well-lit photo of a **single mango leaf** on a plain background.*"
            )

        with gr.Column(scale=1):
            prediction_labels = gr.Label(
                num_top_classes=3,
                label="Top-3 Predictions",
            )
            details_output = gr.Markdown(
                value="Upload a mango leaf image and click **Predict Disease** to view diagnosis and remedies."
            )

    with gr.Accordion("📚 Mango Disease Guide & Remedies (English / हिन्दी)", open=False):
        guide_md = gr.Markdown(value=build_guide_markdown("en"))

    predict_btn.click(
        fn=predict_mango_leaf,
        inputs=[image_input, language_input],
        outputs=[prediction_labels, details_output],
    )
    language_input.change(
        fn=lambda lbl: build_guide_markdown("hi" if lbl.startswith("हिन्दी") else "en"),
        inputs=language_input,
        outputs=guide_md,
    )


if __name__ == "__main__":
    demo.launch()
