from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv


@dataclass
class _ForestMember:
    model: RandomSurvivalForest
    feature_idx: np.ndarray


class SurvivalForestModel:
    def __init__(
        self,
        members: list[_ForestMember],
        feature_names: list[str],
        feature_importance_vec: np.ndarray,
    ) -> None:
        self.family = "forest"
        self.members = members
        self.feature_names = feature_names
        self._feature_importance = np.asarray(feature_importance_vec, dtype=float)

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        # Each base learner was fit on its own feature subset. Evaluate every
        # learner on the corresponding columns, then average the forest-level
        # risk scores across members.
        risks = []
        for member in self.members:
            risks.append(member.model.predict(x[:, member.feature_idx]))
        return np.mean(np.vstack(risks), axis=0)

    def predict_survival(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        surv_list = []
        for member in self.members:
            # scikit-survival returns one step function per subject. Convert
            # them to a common evaluation grid and average across members.
            surv = member.model.predict_survival_function(x[:, member.feature_idx], return_array=False)
            arr = np.vstack([fn(times) for fn in surv])
            surv_list.append(arr)
        return np.mean(np.stack(surv_list, axis=0), axis=0)

    def feature_importance(self) -> np.ndarray:
        return self._feature_importance.copy()


def _normalize_probabilities(prob: np.ndarray) -> np.ndarray:
    prob = np.asarray(prob, dtype=float)
    prob = np.where(np.isfinite(prob) & (prob > 0.0), prob, 0.0)
    total = float(np.sum(prob))
    if total <= 0.0:
        return np.full(prob.shape[0], 1.0 / prob.shape[0], dtype=float)
    return prob / total


def fit_tree_survival_model(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    penalty_weights: np.ndarray | None = None,
    weighted: bool = False,
    n_estimators: int = 50,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> SurvivalForestModel:
    x_train = np.asarray(x_train, dtype=float)
    n_samples, n_features = x_train.shape
    if n_features == 0:
        raise ValueError("Tree survival model requires at least one feature.")

    y_train = Surv.from_arrays(event=np.asarray(event_train, dtype=bool), time=np.asarray(time_train, dtype=float))
    subset_size = max(1, int(math.ceil(math.sqrt(n_features))))
    rng = np.random.default_rng(int(random_state))

    if weighted and penalty_weights is not None:
        weights = np.asarray(penalty_weights, dtype=float)
        # In the penalized models, smaller weights mean "shrink this feature
        # less." For forests there is no coefficient penalty, so we use the
        # inverse weights as feature proposal probabilities: prior-important
        # features are sampled into tree-specific feature subsets more often.
        proposal_prob = _normalize_probabilities(1.0 / np.maximum(weights, 1e-4))
    else:
        # Baseline forest: every feature is proposed with equal probability.
        proposal_prob = np.full(n_features, 1.0 / n_features, dtype=float)

    members: list[_ForestMember] = []
    inclusion_counts = np.zeros(n_features, dtype=float)

    for tree_idx in range(int(n_estimators)):
        # Draw a tree-specific feature subset using the proposal probabilities.
        # This is where the prior enters the forest: important features are not
        # forced into every tree, but they are exposed to the ensemble more
        # often than low-prior features.
        feature_idx = np.sort(
            rng.choice(n_features, size=min(subset_size, n_features), replace=False, p=proposal_prob).astype(int)
        )
        inclusion_counts[feature_idx] += 1.0

        # Fit one survival tree on the selected columns only. Averaging many
        # such one-tree forests gives a lightweight random-survival-forest
        # ensemble whose stochastic feature access is prior-weighted.
        model = RandomSurvivalForest(
            n_estimators=1,
            max_features=len(feature_idx),
            min_samples_split=int(min_samples_split),
            min_samples_leaf=int(min_samples_leaf),
            bootstrap=True,
            n_jobs=1,
            random_state=int(rng.integers(0, 2**32 - 1)),
        )
        model.fit(x_train[:, feature_idx], y_train)
        members.append(_ForestMember(model=model, feature_idx=feature_idx))

    importance = inclusion_counts / max(float(np.sum(inclusion_counts)), 1.0)
    return SurvivalForestModel(
        members=members,
        feature_names=list(feature_names),
        feature_importance_vec=importance,
    )
