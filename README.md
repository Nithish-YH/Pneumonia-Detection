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

The custom CNN has 1.17M parameters and trained for 23 epochs, about 35 minutes on a Kaggle T4. The decision
threshold (0.80) was chosen on validation data to reach at least 95% recall.

**Headline: the official Kermany test set (564 images after de-duplication).** Both classes
here come from the same hospital, so the model has to tell pneumonia from normal
within one source.

| Model | ROC-AUC | Recall | Specificity | Precision | F1 | Accuracy |
|---|---|---|---|---|---|---|
| **Custom CNN** | **0.969** | **98.9%** | **77.1%** | **87.6%** | **0.929** | **90.6%** |
| MobileNetV2 (transfer) | 0.939 | 95.7% | 69.6% | 83.8% | 0.893 | 85.8% |

The CNN missed only 4 of 350 pneumonia cases. Most of its errors are false alarms on normal
X-rays, which is the trade-off you want for screening. The full test set, which adds 1,246
adult normal X-rays, gives a ROC-AUC of 0.995 and 97.1% accuracy. Those extra images are all
normal, so the per-source numbers above are the fair measure.

<p>
<img src="reports/cnn/confusion_matrix.png" width="32%">
<img src="reports/cnn/roc_curve.png" width="32%">
</p>

![training curves](reports/cnn/training_curves.png)

### What the data audit found

Before de-duplication there were 23,249 images; after it there were 13,758 unique ones
(`reports/data_manifest.json`).
- The Kaggle download contains a nested second copy of the whole dataset.
- **All 1,345 viral-pneumonia images in the COVID-19 Radiography Database matched Kermany
  images** (that database took them from Kermany). Without perceptual-hash de-duplication,
  copies of test images could have ended up in training and inflated the test scores.

### Limitations

- After de-duplication, the second dataset adds only *normal adult* X-rays. Every pneumonia
  case is therefore pediatric (Kermany), and the model may lean towards "Normal" for adult
  X-rays. Fixing this needs adult pneumonia data, for example the RSNA Pneumonia Detection
  Challenge.
- Validation AUC (about 0.999) is higher than Kermany test AUC (0.969). This matches the known
  shift between the Kermany train and test sets.
- This is a study project, not a clinical tool.

## Project report

A plain-language report covers how to run and reproduce the project, the system design, why each choice was made, exact results and split ratios, and what every metric means. It's in [docs/Pneumonia_Detection_Project_Report.pdf](docs/Pneumonia_Detection_Project_Report.pdf), and there's an [editable Word version](docs/Pneumonia_Detection_Project_Report.docx).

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
