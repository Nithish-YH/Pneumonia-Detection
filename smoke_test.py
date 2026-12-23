"""Checks that the model loads, preprocessing adapts different input formats, and the app works.

Run:  python smoke_test.py
"""
import glob
import io
import os

import numpy as np
from PIL import Image

import preprocess
from app import app, run_model

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = sorted(glob.glob(os.path.join(HERE, "sample_images", "*.jpeg")))


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_dicom(gray_u8, monochrome1=False):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("x.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "DX"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1" if monochrome1 else "MONOCHROME2"
    ds.Rows, ds.Columns = gray_u8.shape
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    arr = (gray_u8.astype(np.uint16) * 16)  # 12-bit range
    if monochrome1:
        arr = 4095 - arr
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    ds.save_as(buf)
    return buf.getvalue()


def predict(data, name):
    p = preprocess.process(data, name)
    assert p.tensor.shape == (1, 500, 500, 1) and p.tensor.dtype == np.float32
    assert 0.0 <= p.tensor.min() and p.tensor.max() <= 1.0
    return run_model(p.tensor), p


def main():
    print("== Sample images ==")
    for f in SAMPLES:
        prob, _ = predict(open(f, "rb").read(), os.path.basename(f))
        print(f"{os.path.basename(f):26s} {'Positive' if prob >= .5 else 'Negative':9s} {prob:.3f}")

    print("\n== Same X-ray in different formats (label must not change) ==")
    for src, expect_pos in ((SAMPLES[4], True), (SAMPLES[1], False)):
        base = Image.open(src).convert("L")
        g = np.asarray(base)
        variants = {
            "original .jpeg": (open(src, "rb").read(), "a.jpeg"),
            "grayscale PNG": (png_bytes(base), "a.png"),
            "RGB PNG": (png_bytes(base.convert("RGB")), "a.png"),
            "RGBA PNG": (png_bytes(base.convert("RGBA")), "a.png"),
            "16-bit PNG": (png_bytes(Image.fromarray(g.astype(np.uint16) * 257)), "a.png"),
            "2400px upscaled": (png_bytes(base.resize((2400, 1800))), "big.png"),
            "DICOM MONOCHROME2": (make_dicom(g), "a.dcm"),
            "DICOM MONOCHROME1": (make_dicom(g, monochrome1=True), "a.dcm"),
        }
        print(os.path.basename(src), "expected", "Positive" if expect_pos else "Negative")
        for name, (data, fn) in variants.items():
            prob, p = predict(data, fn)
            print(f"  {name:20s} {prob:.3f}  warnings={len(p.warnings)}")
            assert (prob >= 0.5) == expect_pos, f"label changed for {name}"
    dicom_mono1 = variants["DICOM MONOCHROME1"][0]
    src = SAMPLES[4]

    print("\n== Bad inputs ==")
    bad = {
        "text file": (b"hello", "x.png"),
        "wrong extension": (png_bytes(base), "x.exe"),
        "tiny image": (png_bytes(Image.new("L", (10, 10))), "x.png"),
        "corrupt DICOM": (b"not dicom", "x.dcm"),
    }
    for name, (data, fn) in bad.items():
        try:
            preprocess.process(data, fn)
        except preprocess.InvalidImageError as e:
            print(f"{name:16s} rejected: {e}")
        else:
            raise AssertionError(f"{name} should have been rejected")

    colour = Image.fromarray(np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8))
    _, p = predict(png_bytes(colour), "photo.png")
    assert any("coloured" in w for w in p.warnings)
    print("colour photo      accepted with warning")

    print("\n== Web app ==")
    c = app.test_client()
    assert c.get("/").status_code == 200
    r = c.post("/", data={"imagefile": (io.BytesIO(open(src, "rb").read()), "x.jpeg")},
               content_type="multipart/form-data")
    assert r.status_code == 200 and b"Pneumonia likely" in r.data and b"data:image/png;base64" in r.data
    r = c.post("/", data={"imagefile": (io.BytesIO(b"hi"), "x.txt")}, content_type="multipart/form-data")
    assert b"Unsupported file type" in r.data
    r = c.post("/api/predict", data={"imagefile": (io.BytesIO(make_dicom(np.asarray(Image.open(src).convert("L")), True)), "a.dcm")},
               content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200 and j["positive"] and j["source"] == "DICOM"
    print("OK")


if __name__ == "__main__":
    main()
