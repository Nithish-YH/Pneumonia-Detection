"""Quick check that the current model loads, predicts and the web app works.
Run: python smoke_test.py   (uses models/model.keras if present, else the baseline .h5)"""
import glob
import io
import os

from app import app, predictor

here = os.path.dirname(os.path.abspath(__file__))
print("Model:", predictor.meta["name"], "| threshold", predictor.threshold)
samples = sorted(glob.glob(os.path.join(here, "sample_images", "*.jpeg")))
correct = 0
for f in samples:
    r = predictor.predict(f)
    name = os.path.basename(f)
    truth = "Normal" if name.startswith("IM-") else "Pneumonia" if name.startswith("person") else "?"
    correct += r["label"] == truth
    print(f"{name:28s} truth {truth:9s} pred {r['label']:9s} p={r['probability']:.3f}")
print(f"{correct}/{sum(not os.path.basename(f).startswith('stat') for f in samples)} labelled sample images correct")

c = app.test_client()
assert c.get("/").status_code == 200
with open(samples[0], "rb") as fh:
    r = c.post("/", data={"imagefile": (io.BytesIO(fh.read()), "x.jpeg")},
               content_type="multipart/form-data")
assert r.status_code == 200 and b"Pneumonia probability" in r.data and b"Grad-CAM" in r.data
r = c.post("/", data={"imagefile": (io.BytesIO(b"hi"), "x.txt")}, content_type="multipart/form-data")
assert b"Please upload" in r.data
print("OK")
