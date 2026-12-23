import base64
import io
import os

from flask import Flask, jsonify, render_template, request
from tensorflow.keras.models import load_model

from preprocess import ALLOWED_EXT, InvalidImageError, process

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pneu_cnn_model.h5")
MAX_UPLOAD_MB = 25

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
model = load_model(MODEL_PATH, compile=False)


def data_uri(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run_model(tensor):
    """Return the probability (0-1) that the X-ray shows pneumonia."""
    return float(model.predict(tensor, verbose=0)[0][0])


def analyse(file_storage):
    """Read an upload, adapt it to the model input, predict. Raises InvalidImageError."""
    if file_storage is None or file_storage.filename == "":
        raise InvalidImageError("Please choose an X-ray image first.")
    processed = process(file_storage.read(), file_storage.filename)
    prob = run_model(processed.tensor)
    return processed, prob


def build_result(processed, prob):
    positive = prob >= 0.5
    return {
        "positive": positive,
        "label": "Pneumonia likely" if positive else "No pneumonia detected",
        "probability": round(prob * 100, 1),
        "confidence": round(max(prob, 1 - prob) * 100, 1),
        "original_size": f"{processed.original_size[0]} x {processed.original_size[1]}",
        "source": processed.source,
        "steps": processed.steps,
        "warnings": processed.warnings,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"accept": ",".join(sorted(ALLOWED_EXT)) + ",image/*", "max_mb": MAX_UPLOAD_MB}
    if request.method == "POST":
        try:
            processed, prob = analyse(request.files.get("imagefile"))
        except InvalidImageError as exc:
            ctx["error"] = str(exc)
        else:
            ctx["result"] = build_result(processed, prob)
            ctx["original_img"] = data_uri(processed.display)
            ctx["model_img"] = data_uri(processed.model_input)
    return render_template("index.html", **ctx)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint: curl -F imagefile=@xray.png http://127.0.0.1:5000/api/predict"""
    try:
        processed, prob = analyse(request.files.get("imagefile"))
    except InvalidImageError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(build_result(processed, prob))


@app.errorhandler(413)
def too_large(_):
    return render_template(
        "index.html",
        accept=",".join(sorted(ALLOWED_EXT)) + ",image/*",
        max_mb=MAX_UPLOAD_MB,
        error=f"File is too large (limit {MAX_UPLOAD_MB} MB).",
    ), 413


if __name__ == "__main__":
    # Debug mode reloads the app (and TensorFlow) twice; enable only when editing code:
    #   set FLASK_DEBUG=1   (Windows)   /   export FLASK_DEBUG=1   (macOS/Linux)
    app.run(port=5000, debug=os.environ.get("FLASK_DEBUG") == "1")
