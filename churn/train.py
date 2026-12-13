"""Train the three models, pick one, and save everything the API needs.

Run it with:  python -m churn.train
"""

from __future__ import annotations

import time

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config
from .data import clean, describe, load_raw, split_train_val_test, split_xy
from .evaluate import (
    best_f1_threshold, importance_table, plot_confusion, plot_importance,
    plot_model_comparison, plot_roc_curves, scores_at, write_json,
)
from .models import build_models


def main() -> dict:
    started = time.time()
    print("1. Loading and cleaning the data")
    raw = load_raw()
    df, cleaning = clean(raw)
    facts = describe(df)
    print(f"   {facts['rows']:,} customers, {facts['churn_rate']:.1%} churned, "
          f"{cleaning['total_charges_filled']} TotalCharges values filled")

    X, y = split_xy(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(X, y)
    print(f"   train {len(X_train):,} | validation {len(X_val):,} | test {len(X_test):,}")

    print("2. Cross-validating each model on the training split (5 folds)")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    cv = {}
    models = build_models()
    for name, pipeline in models.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="roc_auc")
        cv[name] = {"mean_roc_auc": round(float(scores.mean()), 4),
                    "std": round(float(scores.std()), 4)}
        print(f"   {name:<20} CV ROC AUC {scores.mean():.4f} +/- {scores.std():.4f}")

    print("3. Fitting on train, choosing the threshold on validation")
    val_proba, val_scores, thresholds = {}, {}, {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_val)[:, 1]
        val_proba[name] = proba
        thresholds[name] = best_f1_threshold(y_val, proba)
        val_scores[name] = scores_at(y_val, proba, thresholds[name])
        print(f"   {name:<20} validation ROC AUC {scores_at(y_val, proba, 0.5)['roc_auc']:.4f}"
              f" | threshold {thresholds[name]:.2f}")

    best_name = max(models, key=lambda n: val_scores[n]["roc_auc"])
    best = models[best_name]
    print(f"   chosen model: {best_name} (highest validation ROC AUC)")

    print("4. Reporting on the test set, once")
    test_results, curves = {}, {}
    for name, pipeline in models.items():
        proba = pipeline.predict_proba(X_test)[:, 1]
        curves[name] = (y_test, proba)
        test_results[name] = scores_at(y_test, proba, thresholds[name])
        print(f"   {name:<20} ROC AUC {test_results[name]['roc_auc']:.4f} "
              f"| recall {test_results[name]['recall']:.3f} "
              f"| precision {test_results[name]['precision']:.3f}")

    best_proba = curves[best_name][1]
    default_cut = scores_at(y_test, best_proba, 0.5)

    print("5. Saving model files and figures")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, pipeline in models.items():
        joblib.dump(pipeline, config.MODEL_DIR / f"{name}.joblib")
    joblib.dump(best, config.MODEL_DIR / "churn_model.joblib")

    plot_model_comparison(test_results)
    plot_roc_curves(curves)
    plot_confusion(y_test, best_proba, thresholds[best_name], best_name)
    plot_importance(best)

    metrics = {
        "model": best_name,
        "threshold": thresholds[best_name],
        "default_threshold_scores": default_cut,
        "test": test_results[best_name],
        "all_models_test": test_results,
        "validation": val_scores,
        "thresholds": thresholds,
        "cross_validation": cv,
        "features": {
            "numeric": config.NUMERIC_FEATURES,
            "binary": config.BINARY_FEATURES,
            "categorical": config.CATEGORICAL_FEATURES,
            "encoded_columns": len(importance_table(best, top_n=999)),
        },
        "top_features": importance_table(best),
        "data": {**facts, "cleaning": cleaning},
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "random_state": config.RANDOM_STATE,
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_seconds": round(time.time() - started, 1),
    }
    write_json(metrics, config.MODEL_DIR / "metrics.json")
    write_json({"model": best_name, "thresholds": thresholds,
                "version": "1.0.0"}, config.MODEL_DIR / "model_meta.json")
    print(f"   saved to {config.MODEL_DIR} and {config.REPORT_DIR}")
    print(f"Done in {metrics['train_seconds']}s")
    return metrics


if __name__ == "__main__":
    main()
