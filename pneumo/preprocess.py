"""One preprocessing function used by training, evaluation AND the web app.

Using the exact same code everywhere avoids train/serve skew: the model sees uploaded
images the same way it saw training images.

Any image the user uploads (any size, aspect ratio, colour mode, 8/16-bit, PNG/JPEG,
rotated phone photos with EXIF tags) is turned into a square grayscale uint8 array:
  1. apply EXIF rotation
  2. convert to 8-bit grayscale (16-bit X-ray PNGs are rescaled, not clipped)
  3. auto-contrast (clip 1% tails) so dark/washed-out scans look like the training data
  4. pad to a square with black borders (keeps the aspect ratio, no stretching)
  5. resize to the model's input size
"""
import io

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DICOM_EXT = {".dcm", ".dicom"}
ALLOWED_EXT = IMAGE_EXT | DICOM_EXT  # accepted by the web app


def _to_grayscale(img: Image.Image) -> Image.Image:
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(arr, [0.5, 99.5])
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        return Image.fromarray(arr.astype(np.uint8), mode="L")
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("L")


def _is_dicom(data: bytes) -> bool:
    return len(data) > 132 and data[128:132] == b"DICM"


def _read_dicom(data: bytes) -> Image.Image:
    """DICOM (hospital format): apply the stored window/level, fix MONOCHROME1, scale to 8-bit."""
    import pydicom
    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array
    if arr.ndim == 3:
        arr = arr[0] if int(ds.get("SamplesPerPixel", 1)) == 1 else arr.mean(axis=-1)
    try:
        try:
            from pydicom.pixels import apply_voi_lut
        except ImportError:
            from pydicom.pixel_data_handlers.util import apply_voi_lut
        arr = apply_voi_lut(arr, ds)
    except Exception:
        pass
    arr = np.asarray(arr, dtype=np.float32)
    if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = arr.max() - arr  # MONOCHROME1 stores bright as low values
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return Image.fromarray(arr.astype(np.uint8), mode="L")


def open_image(src) -> Image.Image:
    """Open a path, bytes or file-like object (any image format or DICOM) as a PIL image."""
    if isinstance(src, str):
        with open(src, "rb") as f:
            src = f.read()
    elif hasattr(src, "read"):
        src = src.read()
    data = bytes(src)
    if _is_dicom(data):
        return _read_dicom(data)
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def colourfulness(img: Image.Image) -> float:
    """Mean saturation (0-1). Chest X-rays are grayscale, so this is close to 0 for them."""
    if img.mode not in ("RGB", "RGBA", "P"):
        return 0.0
    hsv = np.asarray(img.convert("RGB").resize((128, 128)).convert("HSV"), dtype=np.float32)
    return float(hsv[..., 1].mean() / 255.0)


def preprocess(src, size: int) -> np.ndarray:
    """Return a (size, size) uint8 grayscale array ready for the model."""
    img = src if isinstance(src, Image.Image) else open_image(src)
    img = ImageOps.exif_transpose(img)
    img = _to_grayscale(img)
    img = ImageOps.autocontrast(img, cutoff=1)
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(canvas, dtype=np.uint8)


def dhash(path, hash_size: int = 16) -> int:
    """Perceptual difference hash. Resized/re-encoded copies of an image get the same hash,
    which lets us find duplicates across datasets (and stop them leaking into the test set)."""
    img = Image.open(path).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)
