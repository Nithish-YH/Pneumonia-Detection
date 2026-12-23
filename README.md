# Pneumonia Detection (chest X-ray) - baseline app

Flask web app that loads a small Keras CNN (`models/pneu_cnn_model.h5`) and classifies an
uploaded chest X-ray as pneumonia-positive or negative, with a confidence score.

> Baseline for learning/adaptation only. Not a medical device; not for clinical use.

## Run locally

Use Python 3.10 - 3.12 (TensorFlow does not support very new Python versions on every OS).

```bash
python -m venv .venv
# macOS/Linux:  source .venv/bin/activate
# Windows:      .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and upload an image from `sample_images/`
(`IM-*` = normal, `person*_virus_*` = pneumonia).

The app accepts JPG, PNG, BMP, TIFF, WEBP and DICOM (.dcm) in any size. `preprocess.py` converts the
upload to the model's input (grayscale, 500x500, values 0-1), warns about suspicious images (colour photo,
low resolution, low contrast) and the page shows every step. There is also a JSON endpoint:
`curl -F imagefile=@xray.png http://127.0.0.1:5000/api/predict`

Debug/auto-reload mode (slower start, reloads TensorFlow twice): `set FLASK_DEBUG=1` (Windows) before `python app.py`.

## Layout
- `app.py` - Flask app (sigmoid output >= 0.5 = pneumonia)
- `preprocess.py` - adapts any uploaded X-ray to the model input
- `docs/PLAN.md` - project plan, datasets, stages
- `models/` - trained baseline model
- `templates/`, `static/` - UI (HTML, CSS, JS)
- `sample_images/` - a few test X-rays
- `smoke_test.py` - checks the model, the preprocessing for many formats (incl. DICOM) and the web app

## Next steps
Own training pipeline, proper train/val/test split, recall/F1/AUC evaluation, Grad-CAM, own report.
