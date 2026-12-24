"""Train the pneumonia classifier on one or more datasets, then evaluate it on the test set.

Example (Kaggle notebook):
    python train.py \
        --data /kaggle/input/chest-xray-pneumonia/chest_xray \
               /kaggle/input/covid19-radiography-database/COVID-19_Radiography_Dataset \
        --arch cnn --epochs 30

Outputs
    models/model.keras, models/model_meta.json   -> used by the web app
    reports/<arch>/metrics.json + confusion_matrix.png, roc_curve.png, training_curves.png
"""
import argparse
import json
import os
import time

import numpy as np

from pneumo.data import build_cache, load_split


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="dataset root folder(s)")
    ap.add_argument("--arch", default="cnn", choices=["cnn", "mobilenetv2"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-recall", type=float, default=0.95,
                    help="sensitivity target used to choose the decision threshold")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    a = parse()
    import keras
    import tensorflow as tf

    from evaluate import evaluate
    from pneumo.metrics import pick_threshold
    from pneumo.model import build

    keras.utils.set_random_seed(a.seed)
    cache = os.path.join(a.cache_dir, f"size{a.img_size}")
    manifest = build_cache([os.path.abspath(d) for d in a.data], a.img_size, cache, seed=a.seed)

    Xtr, ytr, _ = load_split(cache, "train")
    Xva, yva, _ = load_split(cache, "val")

    # Class weights: pneumonia and normal counts differ a lot between datasets.
    n0, n1 = (ytr == 0).sum(), (ytr == 1).sum()
    class_weight = {0: len(ytr) / (2 * n0), 1: len(ytr) / (2 * n1)}
    print(f"train: {n0} normal / {n1} pneumonia, class weights {class_weight}")

    def ds(X, y, shuffle):
        d = tf.data.Dataset.from_tensor_slices((X[..., None], y.astype("float32")))
        if shuffle:
            d = d.shuffle(len(X), seed=a.seed, reshuffle_each_iteration=True)
        return d.batch(a.batch_size).map(lambda x, t: (tf.cast(x, tf.float32), t)) \
                .prefetch(tf.data.AUTOTUNE)

    model, cam_layer = build(a.arch, a.img_size)
    model.compile(optimizer=keras.optimizers.Adam(a.lr), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc"), keras.metrics.Recall(name="recall"),
                           keras.metrics.Precision(name="precision"), "accuracy"])
    model.summary()

    os.makedirs(a.model_dir, exist_ok=True)
    best_path = os.path.join(a.model_dir, f"best_{a.arch}.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_auc", mode="max",
                                        save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3,
                                          min_lr=1e-6),
    ]
    t0 = time.time()
    hist = model.fit(ds(Xtr, ytr, True), validation_data=ds(Xva, yva, False), epochs=a.epochs,
                     class_weight=class_weight, callbacks=callbacks, verbose=2)
    train_minutes = (time.time() - t0) / 60

    # Choose the decision threshold on VALIDATION data only (the test set stays untouched).
    p_val = model.predict(ds(Xva, yva, False), verbose=0).ravel()
    threshold = pick_threshold(yva, p_val, a.min_recall)
    print(f"Chosen threshold {threshold:.3f} (val recall >= {a.min_recall})")

    model_path = os.path.join(a.model_dir, "model.keras")
    model.save(model_path)
    meta = {
        "name": {"cnn": "Custom CNN", "mobilenetv2": "MobileNetV2 (transfer learning)"}[a.arch],
        "arch": a.arch, "img_size": a.img_size, "scale_in_model": True,
        "threshold": threshold, "min_recall_target": a.min_recall, "gradcam_layer": cam_layer,
        "params": int(model.count_params()), "epochs_run": len(hist.history["loss"]),
        "train_minutes": round(train_minutes, 1), "data": manifest,
    }
    report_dir = os.path.join(a.report_dir, a.arch)
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "history.json"), "w") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in hist.history.items()}, f)

    results = evaluate(model, meta, cache, report_dir, hist.history)
    # Headline = the largest test source that contains BOTH classes (a source with only
    # normal images would make the overall numbers look better than they are).
    fair = [(r["n"], s, r) for s, r in results["by_source"].items() if r["roc_auc"] is not None]
    n, src, r = max(fair) if fair else (results["overall"]["n"], "all sources", results["overall"])
    meta["test_metrics"] = r["at_chosen_threshold"] | {"roc_auc": r["roc_auc"]}
    meta["test_metrics_on"] = f"{src} test set ({n} images)"
    with open(os.path.join(a.model_dir, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {model_path} and model_meta.json; reports in {report_dir}")


if __name__ == "__main__":
    main()
