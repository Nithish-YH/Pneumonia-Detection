"""Load a trained model and predict on any image. Used by the web app."""
import json
import os

import numpy as np
import keras
from PIL import Image

from .gradcam import GradCAM, overlay
from .preprocess import colourfulness, open_image, preprocess


class Predictor:
    """Loads models/model.keras + model_meta.json (written by train.py).

    Falls back to the original baseline models/pneu_cnn_model.h5 (500x500, scaled by 1/255,
    threshold 0.5) if no trained model is present."""

    def __init__(self, model_dir):
        keras_path = os.path.join(model_dir, "model.keras")
        meta_path = os.path.join(model_dir, "model_meta.json")
        if os.path.exists(keras_path) and os.path.exists(meta_path):
            self.model = keras.models.load_model(keras_path, compile=False)
            with open(meta_path) as f:
                self.meta = json.load(f)
        else:
            self.model = keras.models.load_model(
                os.path.join(model_dir, "pneu_cnn_model.h5"), compile=False)
            self.meta = {"name": "Baseline CNN (2025 team project)", "img_size": 500,
                         "scale_in_model": False, "threshold": 0.5, "gradcam_layer": None,
                         "test_metrics": None}
        self.size = self.meta["img_size"]
        self.threshold = self.meta["threshold"]
        self.cam = GradCAM(self.model, self.meta.get("gradcam_layer"))

    def _batch(self, gray):
        x = gray.astype(np.float32)[None, ..., None]
        return x if self.meta["scale_in_model"] else x / 255.0

    def predict(self, src):
        img = open_image(src)
        warnings = []
        if colourfulness(img) > 0.15:
            warnings.append("This looks like a colour photo, not a chest X-ray. "
                            "The result is probably meaningless.")
        w, h = img.size
        if min(w, h) < 32:
            raise ValueError("image too small")
        if min(w, h) < 128:
            warnings.append(f"The image is very small ({w}x{h}); results may be unreliable.")

        gray = preprocess(img, self.size)
        if float(gray.std()) < 12:
            warnings.append("Very low contrast. This may not be a usable X-ray.")
        x = self._batch(gray)
        prob = float(self.model.predict(x, verbose=0)[0][0])
        cam = self.cam.heatmap(x)
        return {
            "label": "Pneumonia" if prob >= self.threshold else "Normal",
            "probability": prob,
            "threshold": self.threshold,
            "model_input": Image.fromarray(gray),
            "gradcam": Image.fromarray(overlay(gray, cam)),
            "warnings": warnings,
        }
