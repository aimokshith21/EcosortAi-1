import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf

# Reduce thread overhead on tight-memory containers
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "waste_model_combined_ft.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"

BIN_STYLES = {
    "cardboard": (
        "#1d4ed8",
        "#eff6ff",
        "BLUE DUSTBIN — Dry / Recyclable Waste",
        "Flatten boxes, remove tape or food grease, and place in the dry recycling bin.",
    ),
    "food organics": (
        "#15803d",
        "#f0fdf4",
        "GREEN DUSTBIN — Wet / Biodegradable Waste",
        "Dispose of food scraps, peels, and compostable organic waste in the wet bin.",
    ),
    "glass": (
        "#1d4ed8",
        "#eff6ff",
        "BLUE DUSTBIN — Dry / Recyclable Waste",
        "Rinse bottles and jars carefully and handle safely before placing in the dry bin.",
    ),
    "metal": (
        "#1d4ed8",
        "#eff6ff",
        "BLUE DUSTBIN — Dry / Recyclable Waste",
        "Rinse cans and tins and avoid sharp edges before placing in the dry recycling bin.",
    ),
}

DEFAULT_BIN_STYLE = (
    "#334155",
    "#f8fafc",
    "CHECK SORTING RULES",
    "Separate dry recyclables and wet biodegradable waste according to local guidelines.",
)


def load_class_names(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name} in project folder.")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        if all(str(k).isdigit() for k in data.keys()):
            return [str(data[str(i)]) for i in range(len(data))]
        return [str(k) for k in data.keys()]

    raise ValueError("Unsupported format in class_names.json.")


def get_target_size(model: tf.keras.Model) -> tuple[int, int]:
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if input_shape and len(input_shape) >= 3 and input_shape[1] and input_shape[2]:
        return int(input_shape[1]), int(input_shape[2])
    return 224, 224


CLASS_NAMES = load_class_names(CLASSES_PATH)
MODEL = tf.keras.models.load_model(MODEL_PATH, compile=False)
IMG_HEIGHT, IMG_WIDTH = get_target_size(MODEL)


def preprocess_image(image: Image.Image) -> np.ndarray:
    rgb = image.convert("RGB").resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.asarray(rgb, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def render_dustbin_card(label: str, confidence: float) -> str:
    accent, bg, bin_title, tip = BIN_STYLES.get(label.strip().lower(), DEFAULT_BIN_STYLE)
    pct = round(confidence * 100, 1)
    return f"""
    <div style="
        border: 1px solid #e2e8f0;
        border-left: 8px solid {accent};
        background: {bg};
        color: #0f172a;
        padding: 16px 18px;
        border-radius: 10px;
        font-family: system-ui, -apple-system, sans-serif;
    ">
        <div style="font-size: 12px; font-weight: 700; letter-spacing: 0.05em; color: {accent}; text-transform: uppercase;">
            Recommended Dustbin
        </div>
        <div style="font-size: 20px; font-weight: 800; color: {accent}; margin-top: 4px;">
            {bin_title}
        </div>
        <div style="margin-top: 10px; font-size: 14px; color: #1e293b;">
            <strong>Predicted Class:</strong> {label} &nbsp;|&nbsp; <strong>Confidence:</strong> {pct}%
        </div>
        <div style="margin-top: 8px; font-size: 14px; color: #334155;">
            <strong>Disposal Tip:</strong> {tip}
        </div>
    </div>
    """


def classify_waste(image: Image.Image | None):
    if image is None:
        empty_card = """
        <div style="
            border: 1px dashed #cbd5e1;
            background: #f8fafc;
            color: #475569;
            padding: 16px 18px;
            border-radius: 10px;
            font-family: system-ui, -apple-system, sans-serif;
        ">
            <strong>No Image Selected</strong> — Upload a waste photo and click <strong>Classify Waste</strong>.
        </div>
        """
        return {}, empty_card

    batch = preprocess_image(image)
    preds = MODEL.predict(batch, verbose=0)[0]
    probs = np.asarray(preds, dtype=np.float32)

    total = float(np.sum(probs))
    if total <= 0.0 or total > 1.05 or np.min(probs) < 0.0:
        exp_p = np.exp(probs - np.max(probs))
        probs = exp_p / np.sum(exp_p)

    scores = {
        CLASS_NAMES[i]: float(probs[i])
        for i in range(min(len(CLASS_NAMES), len(probs)))
    }
    top_label = max(scores, key=scores.get)
    top_conf = scores[top_label]
    return scores, render_dustbin_card(top_label, top_conf)


CUSTOM_CSS = """
.gradio-container {
    max-width: 960px !important;
    margin: auto !important;
}
.app-header {
    padding: 18px 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, #ecfdf5 0%, #eff6ff 100%);
    border: 1px solid #dbeafe;
    margin-bottom: 14px;
}
.app-header h1 {
    margin: 0 0 6px 0;
    font-size: 28px;
    color: #0f172a;
}
.app-header p {
    margin: 0;
    color: #334155;
    font-size: 14px;
}
"""

with gr.Blocks(title="EcoSort AI — Waste Classifier") as demo:
    gr.HTML(
        """
        <div class="app-header">
            <h1>EcoSort AI — Smart Waste Classifier</h1>
            <p>Classify waste items into Cardboard, Food Organics, Glass, or Metal and view the recommended dustbin color.</p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Waste Image")
            with gr.Row():
                clear_btn = gr.ClearButton([image_input], value="Clear")
                submit_btn = gr.Button("Classify Waste", variant="primary")

        with gr.Column(scale=1):
            dustbin_card = gr.HTML(
                """
                <div style="
                    border: 1px solid #e2e8f0;
                    background: #f8fafc;
                    color: #475569;
                    padding: 16px 18px;
                    border-radius: 10px;
                ">
                    <strong>Dustbin Recommendation</strong> will appear here after classification.
                </div>
                """
            )
            confidence_box = gr.Label(num_top_classes=4, label="Prediction Confidence")

    submit_btn.click(
        fn=classify_waste,
        inputs=image_input,
        outputs=[confidence_box, dustbin_card],
    )
    image_input.upload(
        fn=classify_waste,
        inputs=image_input,
        outputs=[confidence_box, dustbin_card],
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port, css=CUSTOM_CSS)