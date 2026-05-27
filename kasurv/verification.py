"""Verification diagnostics for knowledge-augmented survival models.

These utilities implement the manuscript-level checks used to diagnose whether
literature-derived feature scores are aligned with a data-driven baseline model
or whether they may be introducing harmful knowledge conflict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _as_feature_value_map(
    values: Mapping[str, float] | Sequence[dict[str, Any]],
    *,
    feature_key: str = "feature",
    value_key: str = "importance",
) -> dict[str, float]:
    if isinstance(values, Mapping):
        return {str(key): float(val) for key, val in values.items()}

    out: dict[str, float] = {}
    for item in values:
        if not isinstance(item, Mapping):
            continue
        feature = str(item.get(feature_key, "")).strip()
        if not feature:
            continue
        out[feature] = float(item.get(value_key, 0.0))
    return out


def normalize_feature_weights(
    values: Mapping[str, float] | Sequence[dict[str, Any]],
    *,
    feature_key: str = "feature",
    value_key: str = "importance",
) -> dict[str, float]:
    raw = _as_feature_value_map(values, feature_key=feature_key, value_key=value_key)
    cleaned = {
        feature: max(float(value), 0.0)
        for feature, value in raw.items()
        if np.isfinite(float(value))
    }
    total = float(sum(cleaned.values()))
    if total <= 0.0:
        return {feature: 0.0 for feature in cleaned}
    return {feature: float(value / total) for feature, value in cleaned.items()}


def scale_feature_weights_01(
    values: Mapping[str, float] | Sequence[dict[str, Any]],
    *,
    feature_key: str = "feature",
    value_key: str = "importance",
) -> dict[str, float]:
    raw = _as_feature_value_map(values, feature_key=feature_key, value_key=value_key)
    cleaned = {
        feature: max(float(value), 0.0)
        for feature, value in raw.items()
        if np.isfinite(float(value))
    }
    if not cleaned:
        return {}
    vmax = float(max(cleaned.values()))
    if vmax <= 0.0:
        return {feature: 0.0 for feature in cleaned}
    return {feature: float(value / vmax) for feature, value in cleaned.items()}


def cosine_alignment(
    baseline_importance: Mapping[str, float] | Sequence[dict[str, Any]],
    feature_scores: Mapping[str, float] | Sequence[dict[str, Any]],
    *,
    baseline_value_key: str = "importance",
    score_value_key: str = "score",
) -> float:
    baseline = normalize_feature_weights(
        baseline_importance,
        value_key=baseline_value_key,
    )
    scores = normalize_feature_weights(
        feature_scores,
        value_key=score_value_key,
    )
    all_features = sorted(set(baseline) | set(scores))
    if not all_features:
        return 0.0

    vec_a = np.asarray([baseline.get(feature, 0.0) for feature in all_features], dtype=float)
    vec_b = np.asarray([scores.get(feature, 0.0) for feature in all_features], dtype=float)
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def conflict_feature_keys(stage2_payload: dict[str, Any]) -> set[str]:
    features = stage2_payload.get("features", {})
    return {
        str(feature_key)
        for feature_key, record in features.items()
        if record.get("aggregate", {}).get("exclusion_reason") == "direct_support_and_contradiction_conflict"
    }


def conflict_feature_keys_from_file(path: str | Path) -> set[str]:
    payload = json.loads(Path(path).read_text())
    return conflict_feature_keys(payload)


def conflict_exposure(
    baseline_importance: Mapping[str, float] | Sequence[dict[str, Any]],
    conflict_features: set[str],
    *,
    baseline_value_key: str = "importance",
) -> float:
    baseline = normalize_feature_weights(
        baseline_importance,
        value_key=baseline_value_key,
    )
    return float(sum(weight for feature, weight in baseline.items() if feature in conflict_features))


def zero_support_exposure(
    baseline_importance: Mapping[str, float] | Sequence[dict[str, Any]],
    feature_scores: Mapping[str, float] | Sequence[dict[str, Any]],
    *,
    baseline_value_key: str = "importance",
    score_value_key: str = "score",
    tol: float = 1e-12,
) -> float:
    baseline = normalize_feature_weights(
        baseline_importance,
        value_key=baseline_value_key,
    )
    scores = _as_feature_value_map(feature_scores, value_key=score_value_key)
    return float(
        sum(
            weight
            for feature, weight in baseline.items()
            if float(scores.get(feature, 0.0)) <= float(tol)
        )
    )


def predictive_deltas(
    baseline_metrics: Mapping[str, float | None],
    augmented_metrics: Mapping[str, float | None],
) -> dict[str, float | None]:
    c0 = baseline_metrics.get("c_index")
    c1 = augmented_metrics.get("c_index")
    b0 = baseline_metrics.get("integrated_brier_score")
    b1 = augmented_metrics.get("integrated_brier_score")
    return {
        "delta_c_index": None if c0 is None or c1 is None else float(c1) - float(c0),
        "delta_integrated_brier_score": None if b0 is None or b1 is None else float(b1) - float(b0),
    }


def harmful_event(
    baseline_metrics: Mapping[str, float | None],
    augmented_metrics: Mapping[str, float | None],
) -> bool:
    deltas = predictive_deltas(baseline_metrics, augmented_metrics)
    delta_c = deltas["delta_c_index"]
    delta_b = deltas["delta_integrated_brier_score"]
    return bool(
        delta_c is not None
        and delta_b is not None
        and delta_c < 0.0
        and delta_b > 0.0
    )


def verification_tuple(
    baseline_importance: Mapping[str, float] | Sequence[dict[str, Any]],
    feature_scores: Mapping[str, float] | Sequence[dict[str, Any]],
    conflict_features: set[str],
    *,
    baseline_metrics: Mapping[str, float | None] | None = None,
    augmented_metrics: Mapping[str, float | None] | None = None,
    baseline_value_key: str = "importance",
    score_value_key: str = "score",
) -> dict[str, Any]:
    output = {
        "align": cosine_alignment(
            baseline_importance,
            feature_scores,
            baseline_value_key=baseline_value_key,
            score_value_key=score_value_key,
        ),
        "conflict_exposure": conflict_exposure(
            baseline_importance,
            conflict_features,
            baseline_value_key=baseline_value_key,
        ),
        "zero_support_exposure": zero_support_exposure(
            baseline_importance,
            feature_scores,
            baseline_value_key=baseline_value_key,
            score_value_key=score_value_key,
        ),
        "n_conflict_features": int(len(conflict_features)),
    }
    if baseline_metrics is not None and augmented_metrics is not None:
        output["predictive_deltas"] = predictive_deltas(baseline_metrics, augmented_metrics)
        output["harmful_event"] = harmful_event(baseline_metrics, augmented_metrics)
    return output


def compute_conflict_gated_priors(
    baseline_importance: Mapping[str, float] | Sequence[dict[str, Any]],
    literature_scores: Mapping[str, float] | Sequence[dict[str, Any]],
    conflict_features: set[str],
    *,
    feature_names: Sequence[str] | None = None,
    baseline_value_key: str = "importance",
    score_value_key: str = "score",
    alpha_min: float = 0.25,
    alpha_mid: float = 0.50,
    low_disagreement: float = 0.02,
    high_disagreement: float = 0.05,
    weight_floor: float = 0.10,
    tol: float = 1e-12,
) -> dict[str, Any]:
    pilot_scaled = scale_feature_weights_01(
        baseline_importance,
        value_key=baseline_value_key,
    )
    pilot_norm = normalize_feature_weights(
        baseline_importance,
        value_key=baseline_value_key,
    )
    lit_raw = _as_feature_value_map(literature_scores, value_key=score_value_key)
    lit_scores = {
        feature: float(min(max(value, 0.0), 1.0))
        for feature, value in lit_raw.items()
        if np.isfinite(float(value))
    }
    lit_norm = normalize_feature_weights(
        lit_scores,
        value_key=score_value_key,
    )

    all_features = list(feature_names) if feature_names is not None else sorted(set(pilot_scaled) | set(lit_scores))
    alpha_map: dict[str, float] = {}
    cox_weights: dict[str, float] = {}
    rsf_scores: dict[str, float] = {}
    diagnostics: dict[str, dict[str, float]] = {}

    for feature in all_features:
        s_j = float(lit_scores.get(feature, 0.0))
        i_j = float(pilot_scaled.get(feature, 0.0))
        h_j = 1.0 if feature in conflict_features else 0.0
        u_j = 1.0 if s_j <= tol else 0.0
        d_j = abs(float(lit_norm.get(feature, 0.0)) - float(pilot_norm.get(feature, 0.0)))

        if h_j >= 1.0:
            alpha_j = 0.0
        elif u_j >= 1.0 and i_j > tol:
            alpha_j = 0.0
        elif d_j >= float(high_disagreement):
            alpha_j = float(alpha_min)
        elif s_j > tol and d_j <= float(low_disagreement):
            alpha_j = 1.0
        elif s_j > tol:
            alpha_j = float(alpha_mid)
        else:
            alpha_j = float(alpha_min)

        z_j = float(alpha_j * s_j + (1.0 - alpha_j) * i_j)
        w_j = float(max(weight_floor, 1.0 - alpha_j * s_j))

        alpha_map[feature] = alpha_j
        cox_weights[feature] = w_j
        rsf_scores[feature] = z_j
        diagnostics[feature] = {
            "alpha": alpha_j,
            "literature_score": s_j,
            "pilot_importance_scaled": i_j,
            "hard_conflict": h_j,
            "zero_support": u_j,
            "disagreement": d_j,
        }

    if not any(value > tol for value in rsf_scores.values()):
        uniform = 1.0 / max(len(all_features), 1)
        rsf_scores = {feature: uniform for feature in all_features}

    return {
        "alpha": alpha_map,
        "cox_weights": cox_weights,
        "rsf_scores": rsf_scores,
        "diagnostics": diagnostics,
    }
