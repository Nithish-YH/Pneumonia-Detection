"""Evaluate a trained model on the held-out test set.

Normally called at the end of train.py. Can also be run on its own:
    python evaluate.py --cache-dir cache/size224 --model-dir models --report-dir reports/cnn
"""
import argparse
import json
import os

import numpy as np

from pneumo.data import load_split
from pneumo.metrics import full_report, plot_all


def evaluate(model, meta, cache_dir, report_dir, history=None):
    X, y, files = load_split(cache_dir, "test")
    x = X[..., None].astype(np.float32)
    if not meta.get("scale_in_model", True):
        x /= 255.0
    p = model.predict(x, batch_size=64, verbose=0).ravel()
    t = meta["threshold"]

    results = {"model": meta.get("name"), "overall": full_report(y, p, t), "by_source": {}}
    sources = np.array([f["source"] for f in files])
    for s in sorted(set(sources)):
        m = sources == s
        results["by_source"][s] = full_report(y[m], p[m], t)

    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    np.save(os.path.join(report_dir, "test_probs.npy"), p)
    plot_all(y, p, t, history, report_dir, meta.get("name", "model"))

    o = results["overall"]["at_chosen_threshold"]
    print(f"\nTEST ({results['overall']['n']} images)  AUC {results['overall']['roc_auc']}  "
          f"acc {o['accuracy']}  recall {o['recall_sensitivity']}  "
          f"specificity {o['specificity']}  precision {o['precision']}  F1 {o['f1']}")
    for s, r in results["by_source"].items():
        rr = r["at_chosen_threshold"]
        print(f"  {s}: n={r['n']} AUC {r['roc_auc']} acc {rr['accuracy']} "
              f"recall {rr['recall_sensitivity']} specificity {rr['specificity']}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--report-dir", default="reports/eval")
    a = ap.parse_args()
    import keras
    model = keras.models.load_model(os.path.join(a.model_dir, "model.keras"), compile=False)
    with open(os.path.join(a.model_dir, "model_meta.json")) as f:
        meta = json.load(f)
    hist_path = os.path.join(os.path.dirname(a.report_dir), meta.get("arch", ""), "history.json")
    history = json.load(open(hist_path)) if os.path.exists(hist_path) else None
    evaluate(model, meta, a.cache_dir, a.report_dir, history)
