# Pneumonia Detection from Chest X-Rays

A deep-learning pipeline and web app that classifies a chest X-ray as **Normal** or
**Pneumonia**. It shows a **Grad-CAM heatmap** of the regions that drove the prediction.

- **Multi-dataset training** on the Kermany pediatric chest X-ray set and the COVID-19
  Radiography Database (normal and viral-pneumonia classes).
- **Leakage-safe data handling.** Near-duplicate images across datasets are detected with
  perceptual hashing, and splits are made at the patient level. No test image, and no resized
  copy of one, is ever trained on.
- **Screening-oriented evaluation.** The decision threshold is chosen on the validation set to
  reach a target sensitivity (default 95%). The test set reports ROC-AUC, recall, specificity,
  precision, F1 and a confusion matrix, both overall and per dataset.
- **Two models.** A custom CNN trained from scratch, plus a MobileNetV2 transfer-learning
  baseline for comparison.
- **The web app takes any image.** It handles any size, aspect ratio, colour mode,
  8- or 16-bit depth and EXIF rotation. A single shared preprocessing function is used for
  training and serving, so the two can't drift apart.

> For learning and demonstration only. This is not a medical device and must not be used for
> diagnosis.

## Results

_To be filled in after training (see `reports/`)._

| Model | ROC-AUC | Recall | Specificity | Precision | F1 |
|---|---|---|---|---|---|
| Custom CNN | – | – | – | – | – |
| MobileNetV2 (transfer) | – | – | – | – | – |

## How it works

```
datasets ─► scan + label from folder names ─► perceptual-hash dedupe ─► patient-level split
        ─► preprocess (gray, autocontrast, pad-to-square, resize) ─► cache (.npy)
        ─► train (augmentation, class weights, early stopping on val AUC)
        ─► pick threshold on validation (recall ≥ 95%) ─► evaluate on test ─► reports/
web app: upload ─► same preprocess ─► model ─► probability + Grad-CAM
```

| File | Purpose |
|---|---|
| `pneumo/preprocess.py` | Shared preprocessing for training and the app, plus the perceptual hash |
| `pneumo/data.py` | Dataset scanning, de-duplication, patient-level splits, caching |
| `pneumo/model.py` | Custom CNN and MobileNetV2 models (augmentation and scaling built in) |
| `pneumo/metrics.py` | Metrics, threshold selection, plots |
| `pneumo/gradcam.py` | Grad-CAM heatmaps |
| `train.py` / `evaluate.py` | Training and test-set evaluation |
| `app.py`, `templates/` | Flask web app; `POST /api/predict` returns JSON |
| `notebooks/train_on_kaggle.ipynb` | One-click training on a free Kaggle GPU |
| `tests/test_pipeline.py` | End-to-end test on a synthetic dataset (CPU, about 1 minute) |

## Train

Use the free GPU on Kaggle: open `notebooks/train_on_kaggle.ipynb` on Kaggle and follow the
first cell. To train locally instead, download the two datasets and run:

```bash
python train.py --data path/to/chest_xray path/to/COVID-19_Radiography_Dataset --arch cnn
```

This writes `models/model.keras` and `models/model_meta.json` (with the threshold, input size
and test metrics), plus plots and `metrics.json` under `reports/cnn/`.

## Run the app

Use Python 3.10–3.12.

```bash
python -m venv .venv
# macOS/Linux:  source .venv/bin/activate
# Windows:      .venv\Scripts\activate
pip install -r requirements.txt
python app.py            # http://127.0.0.1:5000
```

The app loads `models/model.keras` if it exists. Otherwise it falls back to the baseline model
`models/pneu_cnn_model.h5`.

## Tests

```bash
python smoke_test.py            # current model on sample_images/ + app routes
python tests/test_pipeline.py   # full pipeline on synthetic data
```

## Datasets

- Kermany et al., *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for
  Classification*, Mendeley Data, 2018. Kaggle mirror: `paultimothymooney/chest-xray-pneumonia`.
- Chowdhury et al. / Rahman et al., *COVID-19 Radiography Database*. Kaggle:
  `tawsifurrahman/covid19-radiography-database`. Only the Normal and Viral Pneumonia classes
  are used.

## Acknowledgements

This started from [Noothan-am/Pneumonia-detection](https://github.com/Noothan-am/Pneumonia-detection).
Its baseline CNN (`models/pneu_cnn_model.h5`) and original Flask app were the starting point.
The training and evaluation pipeline, data handling, Grad-CAM, preprocessing and UI in this
repository are new.
