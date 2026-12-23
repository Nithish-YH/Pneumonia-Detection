"""Turn any uploaded chest X-ray into the exact tensor the model expects.

The model was trained on 500x500 single-channel images scaled to [0, 1]. Real-world
uploads are different: JPG/PNG photos, RGB screenshots, 16-bit scans, DICOM files from
hospital systems, any resolution. `process()` normalises all of them and records every
step so the UI can show the user what happened to their image.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_SIZE = (500, 500)  # width, height the model was trained on
# The training pipeline (Keras directory loaders) resized with nearest-neighbour, so we do
# the same here. Change this together with the model when we retrain.
RESAMPLE = Image.NEAREST
DISPLAY_MAX = 600  # longest side of the preview shown in the UI

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DICOM_EXT = {".dcm", ".dicom"}
ALLOWED_EXT = IMAGE_EXT | DICOM_EXT


class InvalidImageError(ValueError):
    """The upload cannot be turned into a usable X-ray image."""


@dataclass
class Processed:
    tensor: np.ndarray            # (1, 500, 500, 1) float32 in [0, 1]
    model_input: Image.Image      # what the model actually sees (500x500, grayscale)
    display: Image.Image          # the image as read, grayscale, downscaled for display
    original_size: tuple          # (width, height) of the upload
    source: str                   # "Image (JPEG)", "DICOM", ...
    steps: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Map any numeric image (16-bit, float, DICOM) to 8-bit using robust windowing."""
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float64)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _read_dicom(data: bytes, steps: list, warnings: list) -> np.ndarray:
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover
        raise InvalidImageError("DICOM support needs the 'pydicom' package.") from exc
    try:
        ds = pydicom.dcmread(io.BytesIO(data))
        arr = ds.pixel_array
    except Exception as exc:
        raise InvalidImageError(f"Could not read this DICOM file ({exc.__class__.__name__}).") from exc

    modality = str(ds.get("Modality", "")).upper()
    if modality and modality not in {"CR", "DX"}:
        warnings.append(f"DICOM modality is '{modality}', expected a chest X-ray (CR/DX).")

    if int(ds.get("SamplesPerPixel", 1)) == 1 and arr.ndim == 3:
        arr = arr[0]  # multi-frame: use first frame
        steps.append("Multi-frame DICOM: used the first frame")
    elif arr.ndim == 3:  # colour DICOM -> grayscale
        arr = arr.mean(axis=-1)

    try:  # apply the window/level stored in the file, if any
        try:
            from pydicom.pixels import apply_voi_lut
        except ImportError:
            from pydicom.pixel_data_handlers.util import apply_voi_lut
        arr = apply_voi_lut(arr, ds)
        steps.append("Applied the DICOM window/level (VOI LUT)")
    except Exception:
        pass

    if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = arr.max() - arr  # MONOCHROME1 stores bright = low values; flip to normal
        steps.append("Inverted MONOCHROME1 so bones appear white")
    return _to_uint8(np.asarray(arr))


def _read_image(data: bytes, steps: list, warnings: list):
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format or "image"
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("This file is not a readable image.") from exc

    img = ImageOps.exif_transpose(img)
    mode = img.mode
    steps.append(f"Read {fmt} image, {img.width}x{img.height} px, mode {mode}")

    if mode in {"RGB", "RGBA", "P", "CMYK"}:
        rgb = np.asarray(img.convert("RGB"), dtype=np.int32)
        colourfulness = float(
            (np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])).mean() / 2
        )
        if colourfulness > 12:
            warnings.append("The image is strongly coloured, so it may be a photo or screenshot "
                            "rather than an X-ray. The result may be meaningless.")
        gray = np.asarray(img.convert("L"))
        steps.append("Converted colour to grayscale")
        return gray, f"Image ({fmt})"

    if mode in {"I;16", "I;16L", "I;16B", "I", "F"}:
        gray = _to_uint8(np.asarray(img))
        steps.append("Scaled 16-bit values to 8-bit using the 0.5-99.5 percentile window")
        return gray, f"Image ({fmt}, high bit-depth)"

    return np.asarray(img.convert("L")), f"Image ({fmt})"


def process(data: bytes, filename: str) -> Processed:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXT:
        raise InvalidImageError(
            "Unsupported file type. Use JPG, PNG, BMP, TIFF, WEBP or DICOM (.dcm)."
        )
    steps: list = []
    warnings: list = []

    if ext in DICOM_EXT:
        gray = _read_dicom(data, steps, warnings)
        source = "DICOM"
        steps.insert(0, f"Read DICOM file, {gray.shape[1]}x{gray.shape[0]} px")
    else:
        gray, source = _read_image(data, steps, warnings)

    h, w = gray.shape
    if min(h, w) < 32:
        raise InvalidImageError("The image is too small to analyse.")
    if min(h, w) < 224:
        warnings.append(f"Low resolution ({w}x{h}). Results may be unreliable.")
    if max(h, w) / min(h, w) > 1.8:
        warnings.append("Unusual shape for a chest X-ray; the image will be stretched to a square.")
    if float(gray.std()) < 12:
        warnings.append("Very low contrast. This may not be a usable X-ray.")

    gray_img = Image.fromarray(gray)
    display = gray_img.copy()
    display.thumbnail((DISPLAY_MAX, DISPLAY_MAX))

    model_input = gray_img.resize(MODEL_SIZE, RESAMPLE)
    steps.append(f"Resized to {MODEL_SIZE[0]}x{MODEL_SIZE[1]} (model input size)")
    tensor = (np.asarray(model_input, dtype=np.float32) / 255.0)[None, :, :, None]
    steps.append("Scaled pixel values from 0-255 to 0-1")

    return Processed(tensor, model_input, display, (w, h), source, steps, warnings)
