"""Evaluation utilities for comparing binary classification models."""

from pathlib import Path
import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_classifier(model_name: str, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """Compute honest classification metrics, confusion matrix, and sampled ROC curve."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred.astype(float)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    # Downsample ROC curve points for compact JSON storage & crisp plotting
    if len(fpr) > 120:
        idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr_sample = [round(float(fpr[i]), 4) for i in idx]
        tpr_sample = [round(float(tpr[i]), 4) for i in idx]
    else:
        fpr_sample = [round(float(x), 4) for x in fpr]
        tpr_sample = [round(float(x), 4) for x in tpr]

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "roc_curve": {
            "fpr": fpr_sample,
            "tpr": tpr_sample,
        },
    }


def extract_feature_importances(pipeline: Any, top_n: int = 15) -> List[Dict[str, Any]]:
    """Extract interpretable feature importance or standardized coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps.get("preprocessor")
    estimator = pipeline.named_steps.get("model")
    if preprocessor is None or estimator is None:
        return []

    try:
        feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        return []

    # Clean ColumnTransformer prefixes for readability
    clean_names = [
        name.replace("num__", "").replace("bin__", "").replace("cat__", "")
        for name in feature_names
    ]

    if hasattr(estimator, "feature_importances_"):
        raw_vals = estimator.feature_importances_
        metric_type = "Importance"
    elif hasattr(estimator, "coef_"):
        raw_vals = np.abs(estimator.coef_[0])
        metric_type = "Abs Coefficient"
    else:
        return []

    items = [
        {"feature": name, "score": round(float(val), 4), "type": metric_type}
        for name, val in zip(clean_names, raw_vals)
    ]
    items.sort(key=lambda x: x["score"], reverse=True)
    return items[:top_n]


def save_evaluation_artifacts(
    results: Dict[str, Any],
    json_path: Path,
    csv_path: Path,
) -> None:
    """Persist evaluation metrics to JSON and a flat summary CSV for reports."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    rows = []
    for model_res in results.get("models", []):
        cm = model_res["confusion_matrix"]
        rows.append(
            {
                "Model": model_res["model_name"],
                "Selected": "Yes" if model_res["model_name"] == results.get("selected_model") else "No",
                "Accuracy": model_res["accuracy"],
                "Precision": model_res["precision"],
                "Recall": model_res["recall"],
                "F1-Score": model_res["f1_score"],
                "ROC-AUC": model_res["roc_auc"],
                "True Negatives": cm["tn"],
                "False Positives": cm["fp"],
                "False Negatives": cm["fn"],
                "True Positives": cm["tp"],
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
