import base64
import io
import os

from flask import Flask, jsonify, render_template, request

from pneumo.predictor import Predictor
from pneumo.preprocess import ALLOWED_EXT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "models"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15 MB
predictor = Predictor(MODEL_DIR)


def _data_uri(pil_img, fmt="PNG"):
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _run(file):
    """Validate the upload and predict. Returns (result_dict, error_message)."""
    if file is None or file.filename == "":
        return None, "Please choose an image file."
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return None, "Please upload an image (JPG, PNG, BMP, TIFF, WebP or DICOM)."
    data = file.read()
    try:
        r = predictor.predict(data)
    except ValueError as e:
        if "too small" in str(e):
            return None, "The image is too small to analyse."
        return None, "That file could not be read as an image."
    except Exception:
        return None, "That file could not be read as an image."
    r["filename"] = file.filename
    return r, None


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"model": predictor.meta}
    if request.method == "POST":
        r, err = _run(request.files.get("imagefile"))
        if err:
            ctx["error"] = err
        else:
            ctx["result"] = {
                **{k: r[k] for k in ("label", "probability", "threshold", "warnings", "filename")},
                "input_img": _data_uri(r["model_input"]),
                "cam_img": _data_uri(r["gradcam"]),
            }
    return render_template("index.html", **ctx)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    r, err = _run(request.files.get("imagefile"))
    if err:
        return jsonify({"error": err}), 400
    return jsonify({k: r[k] for k in ("label", "probability", "threshold", "warnings")})


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", model=predictor.meta,
                           error="That file is too large (max 15 MB)."), 413


if __name__ == "__main__":
    app.run(port=5000, debug=True)
