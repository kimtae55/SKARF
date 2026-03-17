from __future__ import annotations

import numpy as np

from sim_types import PriorSpec


def build_prior_specs() -> list[PriorSpec]:
    return [
        PriorSpec(name="float_with_uncertainty", uses_uncertainty=True, kind="float_score"),
        PriorSpec(name="rank_with_uncertainty", uses_uncertainty=True, kind="rank"),
        PriorSpec(name="rank_without_uncertainty", uses_uncertainty=False, kind="rank"),
    ]


def _normalize_ranks_desc(score_like: np.ndarray) -> np.ndarray:
    order = np.argsort(-score_like, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, score_like.shape[0] + 1, dtype=float)
    return ranks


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

    if prior_spec.kind == "float_score":
        return score_like
    if prior_spec.kind == "rank":
        return _normalize_ranks_desc(score_like)
    raise ValueError(f"Unsupported prior kind: {prior_spec.kind}")


def prior_values_to_relevance(prior_values: np.ndarray, prior_spec: PriorSpec) -> np.ndarray:
    if prior_spec.kind == "float_score":
        return np.asarray(prior_values, dtype=float)
    if prior_spec.kind == "rank":
        p = prior_values.shape[0]
        if p <= 1:
            return np.ones_like(prior_values, dtype=float)
        return 1.0 - ((np.asarray(prior_values, dtype=float) - 1.0) / (p - 1.0))
    raise ValueError(f"Unsupported prior kind: {prior_spec.kind}")


def prior_to_penalty_weights(prior_values: np.ndarray, prior_spec: PriorSpec, alpha: float, eps: float = 1e-6) -> np.ndarray:
    normalized = prior_values_to_relevance(prior_values, prior_spec)
    weights = np.exp(-alpha * normalized)
    return np.maximum(weights, eps)


def topk_mask(values: np.ndarray, k: int) -> np.ndarray:
    n = int(values.shape[0])
    k = max(0, min(int(k), n))
    mask = np.zeros(n, dtype=bool)
    if k == 0:
        return mask
    order = np.argsort(-np.asarray(values, dtype=float), kind="mergesort")
    mask[order[:k]] = True
    return mask


def adapt_weights_with_conflict(
    base_weights: np.ndarray,
    prior_values: np.ndarray,
    prior_spec: PriorSpec,
    data_importance: np.ndarray,
    selection_tol: float = 1e-8,
) -> np.ndarray:
    data_importance = np.asarray(data_importance, dtype=float)
    data_selected = data_importance > float(selection_tol)
    k = int(np.count_nonzero(data_selected))
    if k <= 0:
        return np.ones_like(base_weights, dtype=float)

    prior_relevance = prior_values_to_relevance(prior_values, prior_spec)
    data_mask = topk_mask(data_importance, k)
    prior_mask = topk_mask(prior_relevance, k)
    matched_mask = data_mask == prior_mask
    return np.where(matched_mask, np.asarray(base_weights, dtype=float), 1.0)
