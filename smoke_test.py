"""Quick check: model loads and the app serves predictions. Run: python smoke_test.py"""
import glob
import io
import os

from app import app, predict_image

here = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(here, "sample_images", "*.jpeg"))):
    label, p = predict_image(f)
    print(f"{os.path.basename(f):28s} {label:8s} {p:.3f}")

c = app.test_client()
assert c.get("/").status_code == 200
with open(sorted(glob.glob(os.path.join(here, "sample_images", "*.jpeg")))[0], "rb") as fh:
    r = c.post("/", data={"imagefile": (io.BytesIO(fh.read()), "x.jpeg")},
               content_type="multipart/form-data")
assert r.status_code == 200 and b"Pneumonia:" in r.data
r = c.post("/", data={"imagefile": (io.BytesIO(b"hi"), "x.txt")}, content_type="multipart/form-data")
assert b"Please upload" in r.data
print("OK")
