"""End-to-end test of the training pipeline on a tiny synthetic dataset (runs on CPU in ~1 min).

Builds two fake datasets with the same folder layouts as the real Kaggle ones, including
duplicate images across datasets, then checks dedupe, splits, training, evaluation and the app.
Run: python tests/test_pipeline.py
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
rng = np.random.default_rng(0)


def fake_xray(pneumonia, size=96):
    a = rng.normal(70, 12, (size, size)).clip(0, 255)
    img = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse([10, 15, 44, 85], fill=30)  # "lungs"
    d.ellipse([52, 15, 86, 85], fill=30)
    if pneumonia:  # opacity in a lung
        x = int(rng.integers(14, 60))
        d.ellipse([x, 40, x + 22, 70], fill=150)
    return img


def make(tmp):
    kermany = os.path.join(tmp, "chest_xray")
    for split, n in (("train", 40), ("val", 4), ("test", 12)):
        for cls, y in (("NORMAL", 0), ("PNEUMONIA", 1)):
            d = os.path.join(kermany, split, cls)
            os.makedirs(d)
            for i in range(n):
                name = f"person{i}_bacteria_{i}.jpeg" if y else f"IM-{i:04d}-0001.jpeg"
                fake_xray(y).save(os.path.join(d, f"{split}_{name}"))
    # The real Kaggle zip contains a nested copy of itself
    shutil.copytree(os.path.join(kermany, "test"), os.path.join(kermany, "chest_xray", "test"))
    os.makedirs(os.path.join(kermany, "__MACOSX"))
    open(os.path.join(kermany, "__MACOSX", "._junk.jpeg"), "wb").write(b"x")

    covid = os.path.join(tmp, "COVID-19_Radiography_Dataset")
    for cls, y, n in (("Normal", 0, 30), ("Viral Pneumonia", 1, 20), ("COVID", 1, 10)):
        d = os.path.join(covid, cls, "images")
        os.makedirs(d)
        os.makedirs(os.path.join(covid, cls, "masks"))
        for i in range(n):
            fake_xray(y).convert("RGB").save(os.path.join(d, f"{cls}-{i}.png"))
    # 3 Kermany TEST images re-used (resized, re-encoded) in the COVID dataset -> must not leak
    src = os.path.join(kermany, "test", "PNEUMONIA")
    for f in sorted(os.listdir(src))[:3]:
        Image.open(os.path.join(src, f)).resize((80, 80)).save(
            os.path.join(covid, "Viral Pneumonia", "images", f"dup_{f}.png"))
    return kermany, covid


def main():
    tmp = tempfile.mkdtemp()
    try:
        kermany, covid = make(tmp)
        out = os.path.join(tmp, "out")
        cmd = [sys.executable, os.path.join(ROOT, "train.py"), "--data", kermany, covid,
               "--img-size", "64", "--epochs", "3", "--batch-size", "16",
               "--cache-dir", os.path.join(out, "cache"), "--model-dir", os.path.join(out, "models"),
               "--report-dir", os.path.join(out, "reports")]
        subprocess.run(cmd, check=True, cwd=ROOT)

        man = json.load(open(os.path.join(out, "cache", "size64", "manifest.json")))
        print("manifest:", json.dumps(man["splits"], indent=1), man["dedupe"])
        s = man["splits"]
        # COVID folder ignored, masks ignored, nested copy + 3 cross-dataset dups removed
        assert man["dedupe"]["duplicates_removed"] >= 24 + 3, man["dedupe"]
        assert s["test"]["by_source"]["chest_xray"] == 24
        total = sum(v["n"] for v in s.values())
        assert total == 2 * 40 + 2 * 4 + 2 * 12 + 30 + 20, total

        # no test image may also be in train/val
        from pneumo.preprocess import dhash
        files = {k: json.load(open(os.path.join(out, "cache", "size64", f"{k}_files.json")))
                 for k in ("train", "val", "test")}
        test_h = {dhash(f["path"]) for f in files["test"]}
        trval_h = {dhash(f["path"]) for k in ("train", "val") for f in files[k]}
        assert not (test_h & trval_h), "test leakage"

        for f in ("model.keras", "model_meta.json"):
            assert os.path.exists(os.path.join(out, "models", f))
        for f in ("metrics.json", "confusion_matrix.png", "roc_curve.png", "training_curves.png"):
            assert os.path.exists(os.path.join(out, "reports", "cnn", f)), f

        # the app works with the newly trained model, on odd inputs too
        os.environ["MODEL_DIR"] = os.path.join(out, "models")
        import app as appmod
        c = appmod.app.test_client()
        assert b"Custom CNN" in c.get("/").data
        odd = [fake_xray(1, 300).resize((300, 180)).convert("RGBA"),       # wide, RGBA
               Image.fromarray(np.asarray(fake_xray(0, 200), np.uint16) * 200)]  # 16-bit
        for img in odd:
            b = io.BytesIO()
            img.save(b, format="PNG")
            r = c.post("/api/predict", data={"imagefile": (io.BytesIO(b.getvalue()), "x.png")},
                       content_type="multipart/form-data")
            assert r.status_code == 200, r.data
            print("api:", r.get_json())
        # DICOM, 16-bit MONOCHROME1 (inverted) like many hospital systems produce
        import pydicom
        from pydicom.dataset import FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = pydicom.Dataset()
        ds.file_meta = meta
        ds.Modality, ds.SOPInstanceUID = "DX", meta.MediaStorageSOPInstanceUID
        px = (4000 - np.asarray(fake_xray(1, 200), np.uint16) * 15).astype(np.uint16)
        ds.Rows, ds.Columns = px.shape
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME1"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
        ds.PixelData = px.tobytes()
        b = io.BytesIO()
        pydicom.dcmwrite(b, ds, enforce_file_format=True)
        r = c.post("/api/predict", data={"imagefile": (io.BytesIO(b.getvalue()), "scan.dcm")},
                   content_type="multipart/form-data")
        assert r.status_code == 200, r.data
        print("dicom:", r.get_json())
        from pneumo.preprocess import open_image
        assert np.asarray(open_image(b.getvalue())).mean() < 128  # inverted back: dark background

        r = c.post("/", data={"imagefile": (io.BytesIO(b"not an image"), "x.png")},
                   content_type="multipart/form-data")
        assert b"could not be read" in r.data
        print("PIPELINE TEST OK")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
