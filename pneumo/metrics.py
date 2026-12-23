"""Evaluation metrics and plots."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)


def at_threshold(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(t), 4),
        "accuracy": accuracy_score(y, pred),
        "recall_sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def full_report(y, p, t):
    r = {"n": int(len(y)), "normal": int((y == 0).sum()), "pneumonia": int((y == 1).sum())}
    r["roc_auc"] = roc_auc_score(y, p) if len(set(y)) > 1 else None
    r["at_chosen_threshold"] = at_threshold(y, p, t)
    r["at_0.5"] = at_threshold(y, p, 0.5)
    return _round(r)


def pick_threshold(y_val, p_val, min_recall=0.95):
    """Highest threshold that still catches >= min_recall of pneumonia cases on validation.

    For screening, a missed pneumonia (false negative) costs more than a false alarm, so we
    fix the sensitivity we want and take the best specificity that allows."""
    best = 0.5
    for t in np.unique(np.round(p_val, 4))[::-1]:
        if recall_score(y_val, (p_val >= t).astype(int), zero_division=0) >= min_recall:
            best = float(t)
            break
    return best


def _round(o):
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, (float, np.floating)):
        return round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


def plot_all(y, p, t, history, out_dir, title):
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    cm = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Normal", "Pneumonia"])
    ax.set_yticks([0, 1], ["Normal", "Pneumonia"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{title}\nthreshold = {t:.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    if len(set(y)) > 1:
        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y, p):.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (recall)")
        ax.set_title(f"ROC curve - {title}")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "roc_curve.png"), dpi=150)
        plt.close(fig)

    if history:
        keys = [k for k in ("loss", "auc", "recall") if k in history]
        fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.4))
        for ax, k in zip(np.atleast_1d(axes), keys):
            ax.plot(history[k], label="train")
            if f"val_{k}" in history:
                ax.plot(history[f"val_{k}"], label="validation")
            ax.set_title(k)
            ax.set_xlabel("epoch")
            ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=150)
        plt.close(fig)
