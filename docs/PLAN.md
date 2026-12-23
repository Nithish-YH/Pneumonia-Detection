# Project plan: Pneumonia detection from chest X-rays

Scope: an undergraduate-level project that is simple, finishable and honest. Own training
pipeline, a fair evaluation, a practical web app that accepts any X-ray, and our own report.

## Data
| Role | Dataset | Notes |
|---|---|---|
| Main (train / val / test) | Kaggle "Chest X-Ray Images (Pneumonia)", 5,863 pediatric images, NORMAL vs PNEUMONIA | Re-split by patient (IDs are in file names). The official val folder has only 16 images. |
| Extra data / external test | RSNA Pneumonia Detection Challenge (Kaggle), adult X-rays in DICOM | Independent of the main set. Label 1 = lung opacity, 0 = otherwise. Use a balanced subset (about 2,000 images). |

Do NOT use the "COVID-19 Radiography Database" as an independent test set: its viral-pneumonia
and part of its normal images are copied from the main Kaggle set above, which would leak test data.

## Stages (each on its own branch, merged by pull request)
1. `feature/ui-and-preprocessing` - new UI, accepts JPG/PNG/TIFF/16-bit/DICOM and adapts them to the model input. DONE
2. `feature/data-and-baseline` - patient-level split, augmentation, class weights; retrain the baseline CNN; test metrics.
3. `feature/transfer-learning` - fine-tune DenseNet121 or EfficientNet-B0; compare with the baseline.
4. `feature/external-validation` - add the RSNA subset: test on it, then train on the mix, test on both.
5. `feature/gradcam` - heatmap shown next to the prediction in the app.
6. `docs/report` - README and report from our own results.

## Metrics to report
Recall (sensitivity), precision, F1, ROC-AUC, confusion matrix on a held-out test set. Accuracy alone is misleading
because the data is imbalanced. Choose the threshold to favour recall (a missed case is worse than a false alarm).

## Tools
Python 3.12, TensorFlow/Keras, scikit-learn, pydicom, Pillow, Flask. Training on Kaggle Notebooks or Colab (free GPU).

## Known limits to state in the report
Single-source pediatric data, label noise, possible dataset artifacts, no clinical validation. Educational use only.
