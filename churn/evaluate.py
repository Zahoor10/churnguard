"""Metrics, threshold selection and the report figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)

from . import config
from .features import feature_names

plt.rcParams.update({
    "figure.dpi": 140,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})
INK = "#251f21"
TEAL = "#73a89a"
RED = "#ed313e"


def scores_at(y_true, proba, threshold: float) -> dict:
    """Every headline number for one threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_negative": int(tn),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Pick the cut-off that maximises F1 on data the model has not seen.

    This is why the validation split exists. Choosing the threshold on the test
    set would quietly tune the model on the data used to report it.
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def _save(fig, name: str) -> str:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORT_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_model_comparison(results: dict[str, dict], path_name="model_comparison.png") -> str:
    """Grouped bars: the same four metrics for the three models, on the test set."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
    names = list(results)
    x = np.arange(len(metrics))
    width = 0.8 / len(names)
    colors = [TEAL, "#c9b8a8", "#585254"]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, name in enumerate(names):
        values = [results[name][m] for m in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, values, width,
                      label=name.replace("_", " "), color=colors[i % len(colors)])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Three models on the held-out test set", loc="left", color=INK)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.14))
    return _save(fig, path_name)


def plot_roc_curves(curves: dict[str, tuple], path_name="roc_curves.png") -> str:
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    colors = [TEAL, "#c9b8a8", "#585254"]
    for i, (name, (y_true, proba)) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2,
                label=f"{name.replace('_', ' ')} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#c0bebf", linewidth=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curves, test set", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return _save(fig, path_name)


def plot_confusion(y_true, proba, threshold: float, model_name: str,
                   path_name="confusion_matrix.png") -> str:
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.9, 3.4))
    ax.imshow(cm, cmap="BuGn", vmin=0)
    ax.grid(False)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=13,
                color="white" if value > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["stayed", "churned"])
    ax.set_yticks([0, 1], ["stayed", "churned"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"{model_name.replace('_', ' ')} at {threshold:.2f}", loc="left", color=INK)
    return _save(fig, path_name)


def plot_importance(pipeline, top_n: int = 12, path_name="feature_importance.png") -> str:
    """Global feature importance for whichever model won."""
    preprocessor = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    names = feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        title = "What the model leans on (impurity importance)"
    else:
        values = np.abs(model.coef_[0])
        title = "What the model leans on (absolute coefficients)"

    order = np.argsort(values)[-top_n:]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.barh([names[i] for i in order], [values[i] for i in order], color=TEAL)
    ax.set_title(title, loc="left", color=INK, fontsize=9)
    ax.grid(axis="y", visible=False)
    return _save(fig, path_name)


def importance_table(pipeline, top_n: int = 12) -> list[dict]:
    preprocessor = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    names = feature_names(preprocessor)
    values = (model.feature_importances_ if hasattr(model, "feature_importances_")
              else np.abs(model.coef_[0]))
    order = np.argsort(values)[::-1][:top_n]
    total = float(np.sum(values)) or 1.0
    return [{"feature": names[i], "weight": round(float(values[i]), 4),
             "share": round(float(values[i]) / total, 4)} for i in order]


def write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
