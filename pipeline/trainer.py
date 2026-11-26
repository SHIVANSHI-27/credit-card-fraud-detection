"""Leakage-free model training, evaluation, and artifact serialization pipeline."""

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from pipeline.config import (
    BASE_DIR,
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PCA_FEATURES,
    PIPELINE_PATH,
    REFERENCE_BASELINE_PATH,
    SCALER_PATH,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20


def resolve_dataset_path(explicit_path: Optional[Path] = None) -> Path:
    """Locate creditcard.csv from explicit path, data/ directory, repo root, or kagglehub cache."""
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    candidates.extend([DEFAULT_DATASET_PATH, BASE_DIR / "creditcard.csv"])

    kagglehub_root = Path.home() / ".cache" / "kagglehub" / "datasets" / "mlg-ulb" / "creditcardfraud"
    if kagglehub_root.exists():
        candidates.extend(sorted(kagglehub_root.rglob("creditcard.csv"), reverse=True))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find creditcard.csv. Searched: {searched}. "
        "Place creditcard.csv in data/creditcard.csv or pass --data <path>."
    )


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer scaling only Amount while passing V1..V28 in canonical order."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("pca_passthrough", "passthrough", PCA_FEATURES),
            ("amount_scaler", StandardScaler(), ["Amount"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Wrap preprocessing and estimator into a single leakage-free Scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def compute_threshold_curve(
    y_true: pd.Series,
    y_proba: np.ndarray,
    thresholds: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate precision, recall, F1, and confusion counts across probability thresholds."""
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]

    y_arr = np.asarray(y_true, dtype=int)
    rows: List[Dict[str, Any]] = []
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(thresh),
                "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
                "f1_score": float(f1_score(y_arr, y_pred, zero_division=0)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return rows


def evaluate_predictions(
    model_name: str,
    paradigm: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    train_seconds: float,
) -> Dict[str, Any]:
    """Compute full classification metrics, confusion matrix, and threshold sweep."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "model": model_name,
        "paradigm": paradigm,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "train_seconds": round(float(train_seconds), 2),
        "threshold_curve": compute_threshold_curve(y_true, y_proba),
    }


def build_reference_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
    """Compute leakage-free training-split distribution statistics for batch drift monitoring."""
    quantiles = [round(0.1 * i, 1) for i in range(11)]
    features_stats: Dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        arr = X_train[col].to_numpy(dtype=float)
        edges = [round(float(val), 6) for val in np.quantile(arr, quantiles)]
        features_stats[col] = {
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr, ddof=0)), 6),
            "median": round(float(np.median(arr)), 6),
            "p05": round(float(np.quantile(arr, 0.05)), 6),
            "p95": round(float(np.quantile(arr, 0.95)), 6),
            "decile_edges": edges,
        }
    return {
        "source": "creditcard.csv (train split only, random_state=42)",
        "train_rows": int(len(X_train)),
        "train_fraud_rate": round(float(y_train.mean()), 6),
        "features": features_stats,
    }


def _try_train_tensorflow_dnn(
    X_train_scaled: pd.DataFrame,
    y_train: pd.Series,
    X_test_scaled: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Optionally evaluate Keras Dense Neural Network using training-only scaled features."""
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, regularizers
    except Exception as exc:
        return None, f"Skipped ({type(exc).__name__}: {exc})"

    start = time.perf_counter()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    nn_model = keras.Sequential(
        [
            layers.Input(shape=(X_train_scaled.shape[1],)),
            layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    nn_model.compile(optimizer="adam", loss="binary_crossentropy")
    nn_model.fit(
        X_train_scaled,
        y_train,
        epochs=30,
        batch_size=32,
        validation_split=0.1,
        verbose=0,
    )
    elapsed = time.perf_counter() - start

    y_proba = nn_model.predict(X_test_scaled, verbose=0).ravel()
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = evaluate_predictions(
        model_name="Dense Neural Network (Keras)",
        paradigm="Deep Learning",
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        train_seconds=elapsed,
    )
    return metrics, "Evaluated successfully"


def run_training_pipeline(dataset_path: Optional[Path] = None) -> Dict[str, Any]:
    """Execute leakage-free training, evaluate models on stratified test split, and save artifacts."""
    csv_path = resolve_dataset_path(dataset_path)
    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)
    raw_fraud_rows = int((raw_df["Class"] == 1).sum())

    clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    clean_rows = len(clean_df)
    clean_fraud_rows = int((clean_df["Class"] == 1).sum())
    duplicates_removed = raw_rows - clean_rows

    # Drop Time (not used in inference) and isolate features/target BEFORE any fitting
    X = clean_df[FEATURE_COLUMNS].copy()
    y = clean_df["Class"].astype(int).copy()

    # Record raw Amount mean/std across full clean dataset solely for leakage-audit comparison
    full_amount_mean = float(X["Amount"].mean())
    full_amount_std = float(X["Amount"].std(ddof=0))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_amount_mean = float(X_train["Amount"].mean())
    train_amount_std = float(X_train["Amount"].std(ddof=0))

    candidates: List[Tuple[str, str, Any]] = [
        (
            "Random Forest Classifier",
            "Bagging Ensemble",
            RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        (
            "XGBoost Classifier",
            "Gradient Boosting",
            xgb.XGBClassifier(
                objective="binary:logistic",
                n_estimators=100,
                learning_rate=0.1,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "MLP Neural Network",
            "Neural Network (Sklearn)",
            MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                alpha=0.001,
                max_iter=30,
                batch_size=256,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    trained_pipelines: Dict[str, Pipeline] = {}
    evaluations: List[Dict[str, Any]] = []

    for model_name, paradigm, estimator in candidates:
        pipe = build_model_pipeline(estimator)
        start = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(
            model_name=model_name,
            paradigm=paradigm,
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            train_seconds=elapsed,
        )
        trained_pipelines[model_name] = pipe
        evaluations.append(metrics)

    # Optionally run TensorFlow Keras DNN using preprocessor fitted ONLY on X_train
    standalone_preprocessor = build_preprocessor()
    X_train_scaled = standalone_preprocessor.fit_transform(X_train)
    X_test_scaled = standalone_preprocessor.transform(X_test)
    tf_metrics, tf_status = _try_train_tensorflow_dnn(X_train_scaled, y_train, X_test_scaled, y_test)
    if tf_metrics is not None:
        evaluations.append(tf_metrics)

    # Select winning Pipeline strictly among deployable Scikit-learn Pipeline candidates by F1-Score
    pipeline_evals = [ev for ev in evaluations if ev["model"] in trained_pipelines]
    best_eval = max(pipeline_evals, key=lambda ev: ev["f1_score"])
    best_model_name = best_eval["model"]
    best_pipeline = trained_pipelines[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, PIPELINE_PATH, compress=3)

    # Also export matched classifier & training-fitted StandardScaler for legacy/API compatibility
    fitted_scaler = copy.deepcopy(
        best_pipeline.named_steps["preprocessor"].named_transformers_["amount_scaler"]
    )
    fitted_scaler.set_output(transform="default")
    fitted_classifier = best_pipeline.named_steps["classifier"]
    joblib.dump(fitted_classifier, MODEL_PATH, compress=3)
    joblib.dump(fitted_scaler, SCALER_PATH, compress=3)

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_source": str(csv_path.name),
        "leakage_free": True,
        "preprocessing_summary": (
            "Stratified 80/20 split performed BEFORE fitting StandardScaler on training Amount only; "
            "preprocessing and classifier bundled inside sklearn.pipeline.Pipeline."
        ),
        "dataset_summary": {
            "raw_rows": raw_rows,
            "raw_fraud_rows": raw_fraud_rows,
            "duplicates_removed": duplicates_removed,
            "clean_rows": clean_rows,
            "clean_fraud_rows": clean_fraud_rows,
            "clean_fraud_rate_pct": round((clean_fraud_rows / clean_rows) * 100.0, 4),
            "train_rows": int(len(X_train)),
            "train_fraud_rows": int((y_train == 1).sum()),
            "test_rows": int(len(X_test)),
            "test_fraud_rows": int((y_test == 1).sum()),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "scaler_audit": {
            "train_only_amount_mean": round(train_amount_mean, 6),
            "train_only_amount_std": round(train_amount_std, 6),
            "full_clean_amount_mean_if_leaked": round(full_amount_mean, 6),
            "full_clean_amount_std_if_leaked": round(full_amount_std, 6),
        },
        "selected_model": best_model_name,
        "selected_metrics": {
            k: best_eval[k]
            for k in ("model", "paradigm", "accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix")
        },
        "tensorflow_status": tf_status,
        "models": evaluations,
        "artifacts": {
            "pipeline_path": str(PIPELINE_PATH.relative_to(BASE_DIR)).replace("\\", "/"),
            "model_path": str(MODEL_PATH.relative_to(BASE_DIR)).replace("\\", "/"),
            "scaler_path": str(SCALER_PATH.relative_to(BASE_DIR)).replace("\\", "/"),
            "reference_baseline_path": str(REFERENCE_BASELINE_PATH.relative_to(BASE_DIR)).replace("\\", "/"),
        },
    }

    REFERENCE_BASELINE_PATH.write_text(
        json.dumps(build_reference_baseline(X_train, y_train), indent=2),
        encoding="utf-8",
    )
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
