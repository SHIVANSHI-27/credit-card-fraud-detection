"""Genuine model-specific SHAP explainability and feature importance service."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import streamlit as st

from pipeline.config import FEATURE_COLUMNS
from services.inference_service import ArtifactBundle, scale_amount_series


@dataclass
class FeatureContribution:
    """Single feature attribution for a local prediction."""

    feature: str
    raw_value: float
    contribution: float


@dataclass
class LocalExplanation:
    """Exact model-specific explanation for a single transaction prediction."""

    method_name: str
    is_shap: bool
    base_value: float
    predicted_probability: float
    contribution_sum: float
    top_contributions: List[FeatureContribution]
    all_contributions: List[FeatureContribution]
    note: str


@st.cache_resource(show_spinner=False)
def _build_shap_explainer_cached(cache_key: Tuple[str, int, int], _classifier: Any) -> Any:
    """Create and cache a SHAP TreeExplainer keyed per classifier instance."""
    import shap

    return shap.TreeExplainer(_classifier)


def _build_shap_explainer(classifier: Any) -> Any:
    """Return cached SHAP TreeExplainer uniquely keyed by classifier type and object identity."""
    key = (type(classifier).__name__, int(getattr(classifier, "n_estimators", 0) or 0), id(classifier))
    return _build_shap_explainer_cached(key, classifier)


def _extract_classifier_and_matrix(
    raw_features: Dict[str, float],
    bundle: ArtifactBundle,
) -> Tuple[Optional[Any], pd.DataFrame, pd.DataFrame]:
    """Prepare raw and preprocessed single-row DataFrames aligned to the active model."""
    raw_df = pd.DataFrame([{col: float(raw_features.get(col, 0.0)) for col in FEATURE_COLUMNS}])[FEATURE_COLUMNS]

    if bundle.pipeline is not None:
        pre = bundle.pipeline.named_steps.get("preprocessor")
        clf = bundle.pipeline.named_steps.get("classifier")
        if pre is not None and clf is not None:
            processed = pre.transform(raw_df)
            proc_df = pd.DataFrame(processed, columns=FEATURE_COLUMNS, index=raw_df.index)
            return clf, raw_df, proc_df

    if bundle.model is not None:
        scaled_amt, _, _ = scale_amount_series(raw_df["Amount"], bundle)
        proc_df = raw_df.copy()
        proc_df["Amount"] = scaled_amt
        return bundle.model, raw_df, proc_df

    return None, raw_df, raw_df


def _extract_class1_shap(explainer: Any, proc_df: pd.DataFrame) -> Tuple[np.ndarray, float]:
    """Normalize SHAP output across SHAP versions (list vs 2D/3D ndarray) for Class 1 Fraud."""
    raw_shap = explainer.shap_values(proc_df)
    expected = explainer.expected_value

    if isinstance(raw_shap, list):
        vals = np.asarray(raw_shap[1], dtype=float)[0]
        exp_arr = np.asarray(expected, dtype=float).ravel()
        base = float(exp_arr[1] if len(exp_arr) > 1 else exp_arr[0])
        return vals, base

    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        vals = arr[0, :, 1]
    elif arr.ndim == 2:
        vals = arr[0]
    else:
        vals = arr.ravel()

    exp_arr = np.asarray(expected, dtype=float).ravel()
    base = float(exp_arr[1] if len(exp_arr) > 1 else exp_arr[0])
    return vals, base


def _tree_path_contributions(classifier: Any, proc_df: pd.DataFrame) -> Tuple[np.ndarray, float]:
    """Exact RandomForest decision-path contribution decomposition (fallback if shap is unavailable)."""
    estimators = getattr(classifier, "estimators_", None)
    if not estimators:
        raise ValueError("Classifier has no tree estimators_ for decision-path decomposition.")

    X_arr = proc_df.to_numpy(dtype=np.float32)
    n_features = X_arr.shape[1]
    total_contrib = np.zeros(n_features, dtype=float)
    total_base = 0.0

    for est in estimators:
        tree = est.tree_
        node_indicator = tree.decision_path(X_arr)
        node_indices = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]
        values = tree.value[:, 0, :]
        row_sums = values.sum(axis=1, keepdims=True)
        probs = np.divide(values, np.where(row_sums == 0, 1.0, row_sums))[:, 1]

        total_base += float(probs[0])
        for pos in range(len(node_indices) - 1):
            parent = int(node_indices[pos])
            child = int(node_indices[pos + 1])
            feat_idx = int(tree.feature[parent])
            if feat_idx >= 0:
                total_contrib[feat_idx] += float(probs[child] - probs[parent])

    n_trees = float(len(estimators))
    return total_contrib / n_trees, total_base / n_trees


def explain_single_prediction(
    raw_features: Dict[str, float],
    bundle: ArtifactBundle,
    top_k: int = 10,
) -> LocalExplanation:
    """Compute genuine model-specific SHAP (or exact tree-path fallback) feature attributions."""
    clf, raw_df, proc_df = _extract_classifier_and_matrix(raw_features, bundle)

    if clf is None:
        return LocalExplanation(
            method_name="Model Unavailable (Explanation Disabled)",
            is_shap=False,
            base_value=0.0,
            predicted_probability=0.0,
            contribution_sum=0.0,
            top_contributions=[],
            all_contributions=[],
            note="No trained ML model is loaded; SHAP explanations require an active trained model.",
        )

    pred_prob = float(clf.predict_proba(proc_df)[0][1])

    shap_error: Optional[str] = None
    try:
        explainer = _build_shap_explainer(clf)
        contrib_vec, base_val = _extract_class1_shap(explainer, proc_df)
        method_name = "SHAP TreeExplainer (Class 1 Fraud Contribution)"
        is_shap = True
        note = (
            f"Exact additive Shapley explanation for {type(clf).__name__}: "
            f"base rate ({base_val:.4f}) + sum of SHAP values ({float(contrib_vec.sum()):+.4f}) "
            f"= predicted probability ({pred_prob:.4f})."
        )
    except Exception as exc:
        shap_error = f"{type(exc).__name__}: {exc}"
        contrib_vec, base_val = _tree_path_contributions(clf, proc_df)
        method_name = "Tree Decision-Path Decomposition"
        is_shap = False
        note = (
            f"SHAP unavailable ({shap_error}); computed exact forest decision-path decomposition "
            f"summing from base ({base_val:.4f}) to prediction ({pred_prob:.4f})."
        )

    all_items = [
        FeatureContribution(
            feature=feat,
            raw_value=float(raw_df.iloc[0][feat]),
            contribution=float(contrib_vec[idx]),
        )
        for idx, feat in enumerate(FEATURE_COLUMNS)
    ]
    sorted_items = sorted(all_items, key=lambda item: abs(item.contribution), reverse=True)

    return LocalExplanation(
        method_name=method_name,
        is_shap=is_shap,
        base_value=float(base_val),
        predicted_probability=pred_prob,
        contribution_sum=float(np.sum(contrib_vec)),
        top_contributions=sorted_items[:top_k],
        all_contributions=sorted_items,
        note=note,
    )


def get_active_classifier_name(bundle: ArtifactBundle) -> str:
    """Return human-readable classifier name for global feature importance titles."""
    clf = None
    if bundle.pipeline is not None:
        clf = bundle.pipeline.named_steps.get("classifier")
    elif bundle.model is not None:
        clf = bundle.model
    return type(clf).__name__ if clf is not None else "Unavailable"


def get_global_feature_importance(bundle: ArtifactBundle, top_k: int = 15) -> pd.DataFrame:
    """Return actual model feature importances from the trained classifier when available."""
    clf = None
    if bundle.pipeline is not None:
        clf = bundle.pipeline.named_steps.get("classifier")
    elif bundle.model is not None:
        clf = bundle.model

    importances = getattr(clf, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["Feature", "Importance", "Share (%)"])

    imp_arr = np.asarray(importances, dtype=float)
    df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS[: len(imp_arr)],
            "Importance": imp_arr,
            "Share (%)": np.round(imp_arr * 100.0, 2),
        }
    )
    return df.sort_values(by="Importance", ascending=False).head(top_k).reset_index(drop=True)
