"""Train, evaluate, compare, and persist Logistic Regression and Random Forest models."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    ALL_MODEL_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CLEANED_DATA_PATH,
    EVAL_REPORT_CSV_PATH,
    EVAL_RESULTS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SAMPLE_DATA_PATH,
    SAVED_MODEL_DIR,
)
from ml.evaluate_model import (
    evaluate_classifier,
    extract_feature_importances,
    save_evaluation_artifacts,
)
from ml.preprocessing import build_feature_matrix


def _build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric, binary, and categorical inputs."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def train_and_select_model(
    data_path: Path | None = None,
    output_dir: Path = SAVED_MODEL_DIR,
) -> dict:
    """Train Logistic Regression & Random Forest, evaluate both, and save the best model."""
    if data_path is None:
        data_path = CLEANED_DATA_PATH if CLEANED_DATA_PATH.exists() else SAMPLE_DATA_PATH

    if not data_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {data_path}. Run preprocessing first."
        )

    df = pd.read_csv(data_path)
    X = build_feature_matrix(df)
    y = df["no_show"].astype(int)

    # Stratified train/test split with reproducible random seed
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidates = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(scale_numeric=True)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest Classifier": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    trained_models = {}
    eval_list = []

    for name, pipeline in candidates.items():
        print(f"Training {name} on {len(X_train):,} rows...")
        pipeline.fit(X_train, y_train)
        metrics = evaluate_classifier(name, pipeline, X_test, y_test)
        metrics["top_features"] = extract_feature_importances(pipeline, top_n=12)
        eval_list.append(metrics)
        trained_models[name] = pipeline
        print(
            f"  -> Accuracy: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
        )

    # Select best model by ROC-AUC (primary ranking metric for imbalanced data), tie-break by F1-score
    best_metrics = max(eval_list, key=lambda m: (m["roc_auc"], m["f1_score"]))
    best_name = best_metrics["model_name"]
    best_pipeline = trained_models[best_name]

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_PATH.name
    metadata_path = output_dir / MODEL_METADATA_PATH.name
    eval_json_path = output_dir / EVAL_RESULTS_PATH.name
    eval_csv_path = output_dir / EVAL_REPORT_CSV_PATH.name

    joblib.dump(best_pipeline, model_path, compress=3)

    eval_summary = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_file": data_path.name,
        "total_records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "positive_class_rate": round(float(y.mean()), 4),
        "random_state": RANDOM_STATE,
        "selection_criterion": "Highest ROC-AUC (tie-broken by F1-score) on stratified 20% hold-out set",
        "class_imbalance_strategy": "class_weight='balanced' during training",
        "selected_model": best_name,
        "models": eval_list,
        "limitations": [
            "Attendance behavior depends on unrecorded factors such as transport, weather, clinic wait times, and urgent symptoms.",
            "Public dataset covers outpatient appointments in Vitória, ES, Brazil (April–June 2016) and may not generalize directly to other hospitals without retraining.",
            "Predictions are probabilistic risk estimates to support reminder outreach and scheduling optimization — never to deny or restrict patient care.",
            "Because the source dataset uses clinic Neighbourhood instead of clinical specialty, Department is not used as a predictive feature in the ML model.",
        ],
    }

    save_evaluation_artifacts(eval_summary, eval_json_path, eval_csv_path)

    metadata = {
        "model_name": best_name,
        "model_file": model_path.name,
        "trained_at_utc": eval_summary["trained_at_utc"],
        "features": ALL_MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": "no_show (0 = Attended, 1 = No-Show)",
        "metrics": {
            "accuracy": best_metrics["accuracy"],
            "precision": best_metrics["precision"],
            "recall": best_metrics["recall"],
            "f1_score": best_metrics["f1_score"],
            "roc_auc": best_metrics["roc_auc"],
        },
        "total_records": eval_summary["total_records"],
        "train_records": eval_summary["train_records"],
        "test_records": eval_summary["test_records"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSelected model: {best_name} (ROC-AUC={best_metrics['roc_auc']:.4f})")
    print(f"Saved model to: {model_path}")
    return eval_summary


if __name__ == "__main__":
    train_and_select_model()
