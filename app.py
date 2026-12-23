import os
import uuid

import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array, load_img

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pneu_cnn_model.h5")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
IMG_SIZE = (500, 500)  # must match what the model was trained on

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
model = load_model(MODEL_PATH, compile=False)


def predict_image(path):
    """Return (label, pneumonia_probability) for one X-ray image file."""
    img = load_img(path, target_size=IMG_SIZE, color_mode="grayscale")
    x = img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    prob = float(model.predict(x, verbose=0)[0][0])
    return ("Positive" if prob >= 0.5 else "Negative"), prob


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    file = request.files.get("imagefile")
    if file is None or file.filename == "":
        return render_template("index.html", error="Please choose an image file.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return render_template("index.html", error="Please upload a .jpg, .jpeg or .png image.")

    # Never trust the user's filename: save under a random name.
    name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(UPLOAD_DIR, name)
    file.save(path)

    label, prob = predict_image(path)
    return render_template(
        "index.html",
        prediction=f"{label} ({prob * 100:.2f}%)",
        imagePath=f"static/uploads/{name}",
    )


if __name__ == "__main__":
    app.run(port=5000, debug=True)
