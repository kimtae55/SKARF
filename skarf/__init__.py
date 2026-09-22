"""Public SKARF API.

This package is a thin public facade over the internal implementation modules.
It keeps the user-facing API aligned with the paper examples while preserving
the existing implementation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from kasurv.api import build as _build
from kasurv.stage3 import KnowledgeGraph, Neo4jConfig
from kasurv.stage4 import (
    CoxSurvivalModel,
    RandomSurvivalForestModel,
    fit_adaptive_group_lasso_cox,
    fit_adaptive_lasso_cox,
    fit_knowledge_adaptive_group_lasso_cox,
    fit_knowledge_adaptive_lasso_cox,
    fit_knowledge_random_survival_forest as _fit_knowledge_random_survival_forest,
    fit_random_survival_forest,
    fit_weighted_random_survival_forest,
)
from kasurv.verification import (
    conflict_exposure,
    conflict_feature_keys,
    conflict_feature_keys_from_file,
    cosine_alignment,
    harmful_event,
    predictive_deltas,
    verification_tuple,
    zero_support_exposure,
)


class SKARFKnowledgeGraph:
    """User-facing wrapper whose ``score()`` returns feature scores directly."""

    def __init__(self, graph: KnowledgeGraph) -> None:
        self._graph = graph
        self.last_score_info: dict[str, Any] | None = None
        self.feature_weights: dict[str, float] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)

    def score(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        feature_weights, feature_scores = self._graph.score(*args, **kwargs)
        self.feature_weights = feature_weights
        self.last_score_info = getattr(self._graph, "last_score_info", None)
        return feature_scores

    def score_with_weights(self, *args: Any, **kwargs: Any) -> tuple[dict[str, float], dict[str, float]]:
        feature_weights, feature_scores = self._graph.score(*args, **kwargs)
        self.feature_weights = feature_weights
        self.last_score_info = getattr(self._graph, "last_score_info", None)
        return feature_weights, feature_scores


def build(*args: Any, **kwargs: Any) -> SKARFKnowledgeGraph:
    """Build the KG and return the public SKARF wrapper."""

    return SKARFKnowledgeGraph(_build(*args, **kwargs))


def fit_knowledge_random_survival_forest(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    feature_scores: dict[str, float],
    n_estimators: int = 50,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> RandomSurvivalForestModel:
    """Fit SKARF with the paper-facing call signature.

    The public SKARF API does not expose an exploration mixing parameter; if the
    internal implementation accepts one, it defaults to zero here.
    """

    return _fit_knowledge_random_survival_forest(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        feature_names=feature_names,
        feature_scores=feature_scores,
        epsilon=0.0,
        n_estimators=n_estimators,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )


__all__ = [
    "build",
    "SKARFKnowledgeGraph",
    "KnowledgeGraph",
    "Neo4jConfig",
    "CoxSurvivalModel",
    "RandomSurvivalForestModel",
    "fit_adaptive_lasso_cox",
    "fit_adaptive_group_lasso_cox",
    "fit_knowledge_adaptive_lasso_cox",
    "fit_knowledge_adaptive_group_lasso_cox",
    "fit_random_survival_forest",
    "fit_weighted_random_survival_forest",
    "fit_knowledge_random_survival_forest",
    "cosine_alignment",
    "conflict_feature_keys",
    "conflict_feature_keys_from_file",
    "conflict_exposure",
    "zero_support_exposure",
    "predictive_deltas",
    "harmful_event",
    "verification_tuple",
]
