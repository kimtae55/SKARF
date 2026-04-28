from __future__ import annotations

import numpy as np

from sim_types import PriorSpec


def build_prior_specs() -> list[PriorSpec]:
    return [
        PriorSpec(name="float_with_uncertainty", uses_uncertainty=True, kind="float_score"),
    ]


def generate_prior_values(
    ground_truth_score: np.ndarray,
    rho: float,
    prior_spec: PriorSpec,
    rng: np.random.Generator,
    noise_kind: str,
) -> np.ndarray:
    ground_truth_score = np.clip(np.asarray(ground_truth_score, dtype=float), 0.0, 1.0)
    if prior_spec.uses_uncertainty:
        if noise_kind == "uniform":
            epsilon = rng.uniform(-1.0, 1.0, size=ground_truth_score.shape[0])
        elif noise_kind == "normal":
            epsilon = rng.normal(loc=0.0, scale=0.35, size=ground_truth_score.shape[0])
        else:
            raise ValueError(f"Unsupported noise_kind: {noise_kind}")
        score_like = np.clip(ground_truth_score + (1.0 - rho) * epsilon, 0.0, 1.0)
    else:
        score_like = ground_truth_score.copy()

    if prior_spec.kind != "float_score":
        raise ValueError(f"Unsupported prior kind: {prior_spec.kind}")
    return score_like


def prior_values_to_relevance(prior_values: np.ndarray, prior_spec: PriorSpec) -> np.ndarray:
    if prior_spec.kind != "float_score":
        raise ValueError(f"Unsupported prior kind: {prior_spec.kind}")
    return np.asarray(prior_values, dtype=float)


def prior_to_penalty_weights(prior_values: np.ndarray, prior_spec: PriorSpec, alpha: float, eps: float = 1e-6) -> np.ndarray:
    normalized = prior_values_to_relevance(prior_values, prior_spec)
    weights = np.exp(-alpha * normalized)
    return np.maximum(weights, eps)
