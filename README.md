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

## Layout
- `app.py` - Flask app and prediction code (input: 500x500 grayscale, scaled by 1/255, sigmoid output >= 0.5 = pneumonia)
- `models/` - trained baseline model
- `templates/index.html` - upload page
- `sample_images/` - a few test X-rays
- `smoke_test.py` - quick check that the model loads and predicts

## Next steps
Own training pipeline, proper train/val/test split, recall/F1/AUC evaluation, Grad-CAM, own report.
