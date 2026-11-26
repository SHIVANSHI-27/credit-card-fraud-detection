"""Tests for genuine SHAP TreeExplainer attributions, fallback path, and feature importance."""

from services.explainability_service import (
    _extract_classifier_and_matrix,
    _tree_path_contributions,
    explain_single_prediction,
    get_global_feature_importance,
)
from services.inference_service import ArtifactBundle
from utils.sample_data import SCENARIO_PRESETS


def test_shap_explanation_exact_additivity(artifact_bundle: ArtifactBundle) -> None:
    """SHAP values plus expected base value equal the exact model predicted probability."""
    payload = SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"]
    explanation = explain_single_prediction(payload, artifact_bundle, top_k=10)

    assert explanation.is_shap
    assert "SHAP" in explanation.method_name
    assert len(explanation.top_contributions) == 10
    assert abs((explanation.base_value + explanation.contribution_sum) - explanation.predicted_probability) < 1e-4


def test_tree_path_fallback_matches_prediction(artifact_bundle: ArtifactBundle) -> None:
    """Pure NumPy forest decision-path decomposition matches predict_proba accurately."""
    payload = SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"]
    clf, _, proc_df = _extract_classifier_and_matrix(payload, artifact_bundle)
    contrib_vec, base_val = _tree_path_contributions(clf, proc_df)
    expected_prob = float(clf.predict_proba(proc_df)[0][1])

    assert abs((base_val + float(contrib_vec.sum())) - expected_prob) < 1e-6


def test_explainability_unavailable_when_no_model_loaded() -> None:
    """Missing model returns non-SHAP diagnostic explanation without fabricating contributions."""
    empty_bundle = ArtifactBundle()
    exp = explain_single_prediction(SCENARIO_PRESETS["Custom Transaction"], empty_bundle)
    assert not exp.is_shap
    assert exp.top_contributions == []


def test_global_feature_importance_from_trained_model(artifact_bundle: ArtifactBundle) -> None:
    """Global feature importance reflects actual trained classifier importances summing <= 100%."""
    imp_df = get_global_feature_importance(artifact_bundle, top_k=15)
    assert len(imp_df) == 15
    assert imp_df["Share (%)"].sum() <= 100.01
    assert imp_df.iloc[0]["Importance"] >= imp_df.iloc[-1]["Importance"]
