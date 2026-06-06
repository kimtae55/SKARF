"""Stage 4 survival learners for KASurv.

This module provides both data-driven and knowledge-augmented survival learners
that consume the deterministic scores returned by Stage 3.

The Cox models are implemented with lifelines. The forest models are
implemented with scikit-survival.
"""

from __future__ import annotations

import math
import inspect
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

try:
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceWarning
except ImportError:  # pragma: no cover
    CoxPHFitter = None
    ConvergenceWarning = Warning

try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
except ImportError:  # pragma: no cover
    RandomSurvivalForest = None
    Surv = None


class CoxSurvivalModel:
    def __init__(self, model: Any, feature_names: list[str], penalty_weights: np.ndarray) -> None:
        self.family = "cox"
        self.model = model
        self.feature_names = list(feature_names)
        self.penalty_weights = np.asarray(penalty_weights, dtype=float)

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(np.asarray(x, dtype=float), columns=self.feature_names)
        risk = self.model.predict_partial_hazard(df).to_numpy().reshape(-1)
        return np.log(np.maximum(risk, 1e-12))

    def predict_survival(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(np.asarray(x, dtype=float), columns=self.feature_names)
        surv_df = self.model.predict_survival_function(df, times=np.asarray(times, dtype=float))
        return surv_df.T.to_numpy(dtype=float)

    def feature_importance(self) -> np.ndarray:
        params = self.model.params_
        return np.asarray([abs(float(params.get(name, 0.0))) for name in self.feature_names], dtype=float)


@dataclass
class _ForestMember:
    model: Any
    feature_idx: np.ndarray


class RandomSurvivalForestModel:
    def __init__(self, members: list[_ForestMember], feature_names: list[str], feature_importance_vec: np.ndarray) -> None:
        self.family = "forest"
        self.members = members
        self.feature_names = list(feature_names)
        self._feature_importance = np.asarray(feature_importance_vec, dtype=float)

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        risks = [member.model.predict(np.asarray(x, dtype=float)[:, member.feature_idx]) for member in self.members]
        return np.mean(np.vstack(risks), axis=0)

    def predict_survival(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        times = np.asarray(times, dtype=float)
        surv_list = []
        for member in self.members:
            surv = member.model.predict_survival_function(x[:, member.feature_idx], return_array=False)
            surv_list.append(np.vstack([_evaluate_step_survival_fn(fn, times) for fn in surv]))
        return np.mean(np.stack(surv_list, axis=0), axis=0)

    def feature_importance(self) -> np.ndarray:
        return self._feature_importance.copy()


def _require_lifelines() -> None:
    if CoxPHFitter is None:
        raise ImportError("lifelines is required for Cox models. Install it with: pip install lifelines")


def _require_sksurv() -> None:
    if RandomSurvivalForest is None or Surv is None:
        raise ImportError(
            "scikit-survival is required for forest models. Install it with: pip install scikit-survival"
        )


def _fit_raw_cox(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    penalizer: float | np.ndarray,
    l1_ratio: float,
    feature_names: list[str],
) -> Any:
    _require_lifelines()
    df = pd.DataFrame(np.asarray(x_train, dtype=float), columns=feature_names)
    df["time"] = np.asarray(time_train, dtype=float)
    df["event"] = np.asarray(event_train, dtype=bool)
    model = CoxPHFitter(penalizer=penalizer, l1_ratio=float(l1_ratio))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            model.fit(df, duration_col="time", event_col="event", show_progress=False)
    return model


def _adaptive_weights_from_ridge(model: Any, feature_names: list[str], eps: float = 1e-4) -> np.ndarray:
    params = model.params_
    coef = np.asarray([abs(float(params.get(name, 0.0))) for name in feature_names], dtype=float)
    weights = 1.0 / np.maximum(coef, float(eps))
    mean_weight = float(np.mean(weights))
    if np.isfinite(mean_weight) and mean_weight > 0.0:
        weights = weights / mean_weight
    return weights


def _normalize_positive(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    vec = np.where(np.isfinite(vec) & (vec > 0.0), vec, 0.0)
    total = float(np.sum(vec))
    if total <= 0.0:
        return np.full(vec.shape[0], 1.0 / max(vec.shape[0], 1), dtype=float)
    return vec / total


def _evaluate_step_survival_fn(fn: Any, times: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    if times.size == 0:
        return np.asarray([], dtype=float)
    try:
        return np.asarray(fn(times), dtype=float)
    except ValueError:
        x_domain = np.asarray(getattr(fn, "x", []), dtype=float)
        y_domain = np.asarray(getattr(fn, "y", []), dtype=float)
        if x_domain.size == 0 or y_domain.size == 0:
            raise
        clipped = np.clip(times, float(x_domain[0]), float(x_domain[-1]))
        vals = np.asarray(fn(clipped), dtype=float)
        vals = np.where(times > float(x_domain[-1]), float(y_domain[-1]), vals)
        vals = np.where(times < float(x_domain[0]), float(y_domain[0]), vals)
        return vals


def _map_feature_weights(feature_names: list[str], weights: dict[str, float] | None, default: float = 1.0) -> np.ndarray:
    if not weights:
        return np.full(len(feature_names), float(default), dtype=float)
    return np.asarray([float(weights.get(name, default)) for name in feature_names], dtype=float)


def _expand_group_weights(
    feature_names: list[str],
    group_assignments: dict[str, str],
    group_weights: dict[str, float],
) -> np.ndarray:
    group_sizes: dict[str, int] = {}
    for feature_name in feature_names:
        group_name = group_assignments.get(feature_name, feature_name)
        group_sizes[group_name] = group_sizes.get(group_name, 0) + 1

    penalty = np.ones(len(feature_names), dtype=float)
    for idx, feature_name in enumerate(feature_names):
        group_name = group_assignments.get(feature_name, feature_name)
        group_weight = float(group_weights.get(group_name, 1.0))
        group_scale = math.sqrt(group_sizes[group_name])
        penalty[idx] = group_weight / max(group_scale, 1.0)

    mean_penalty = float(np.mean(penalty))
    if np.isfinite(mean_penalty) and mean_penalty > 0.0:
        penalty = penalty / mean_penalty
    return penalty


def fit_adaptive_lasso_cox(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    lam: float = 0.1,
    init_penalizer: float | None = None,
) -> CoxSurvivalModel:
    init_penalizer = float(init_penalizer if init_penalizer is not None else max(lam, 1e-3))
    ridge_model = _fit_raw_cox(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=init_penalizer,
        l1_ratio=0.0,
        feature_names=feature_names,
    )
    adaptive_weights = _adaptive_weights_from_ridge(ridge_model, feature_names)
    final_model = _fit_raw_cox(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=float(lam) * adaptive_weights,
        l1_ratio=1.0,
        feature_names=feature_names,
    )
    return CoxSurvivalModel(final_model, feature_names, adaptive_weights)


def fit_adaptive_group_lasso_cox(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    group_assignments: dict[str, str],
    group_weights: dict[str, float],
    lam: float = 0.1,
    init_penalizer: float | None = None,
) -> CoxSurvivalModel:
    init_penalizer = float(init_penalizer if init_penalizer is not None else max(lam, 1e-3))
    ridge_model = _fit_raw_cox(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=init_penalizer,
        l1_ratio=0.0,
        feature_names=feature_names,
    )
    adaptive_weights = _adaptive_weights_from_ridge(ridge_model, feature_names)
    group_penalty = _expand_group_weights(feature_names, group_assignments, group_weights)
    combined_penalty = adaptive_weights * group_penalty
    mean_penalty = float(np.mean(combined_penalty))
    if np.isfinite(mean_penalty) and mean_penalty > 0.0:
        combined_penalty = combined_penalty / mean_penalty

    final_model = _fit_raw_cox(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=float(lam) * combined_penalty,
        l1_ratio=1.0,
        feature_names=feature_names,
    )
    return CoxSurvivalModel(final_model, feature_names, combined_penalty)


def fit_knowledge_adaptive_lasso_cox(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    feature_weights: dict[str, float],
    lam: float = 0.1,
    init_penalizer: float | None = None,
) -> CoxSurvivalModel:
    init_penalizer = float(init_penalizer if init_penalizer is not None else max(lam, 1e-3))
    ridge_model = _fit_raw_cox(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=init_penalizer,
        l1_ratio=0.0,
        feature_names=feature_names,
    )
    adaptive_weights = _adaptive_weights_from_ridge(ridge_model, feature_names)
    knowledge_penalty = _map_feature_weights(feature_names, feature_weights, default=1.0)
    combined_penalty = adaptive_weights * knowledge_penalty
    mean_penalty = float(np.mean(combined_penalty))
    if np.isfinite(mean_penalty) and mean_penalty > 0.0:
        combined_penalty = combined_penalty / mean_penalty

    final_model = _fit_raw_cox(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=float(lam) * combined_penalty,
        l1_ratio=1.0,
        feature_names=feature_names,
    )
    return CoxSurvivalModel(final_model, feature_names, combined_penalty)


def fit_knowledge_adaptive_group_lasso_cox(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    group_assignments: dict[str, str],
    group_weights: dict[str, float],
    lam: float = 0.1,
    init_penalizer: float | None = None,
) -> CoxSurvivalModel:
    return fit_adaptive_group_lasso_cox(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        feature_names=feature_names,
        group_assignments=group_assignments,
        group_weights=group_weights,
        lam=lam,
        init_penalizer=init_penalizer,
    )


def fit_random_survival_forest(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    n_estimators: int = 50,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> RandomSurvivalForestModel:
    _require_sksurv()
    x_train = np.asarray(x_train, dtype=float)
    n_features = x_train.shape[1]
    y_train = Surv.from_arrays(event=np.asarray(event_train, dtype=bool), time=np.asarray(time_train, dtype=float))
    subset_size = max(1, int(math.ceil(math.sqrt(n_features))))
    rng = np.random.default_rng(int(random_state))
    proposal_prob = np.full(n_features, 1.0 / max(n_features, 1), dtype=float)

    members: list[_ForestMember] = []
    inclusion_counts = np.zeros(n_features, dtype=float)
    for _ in range(int(n_estimators)):
        feature_idx = np.sort(
            rng.choice(n_features, size=min(subset_size, n_features), replace=False, p=proposal_prob).astype(int)
        )
        inclusion_counts[feature_idx] += 1.0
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
    return RandomSurvivalForestModel(members, feature_names, importance)


def fit_weighted_random_survival_forest(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    feature_scores: dict[str, float] | None = None,
    per_tree_feature_scores_fn: Callable[[np.ndarray, np.ndarray, list[str]], dict[str, float]] | None = None,
    group_assignments: dict[str, str] | None = None,
    group_scores: dict[str, float] | None = None,
    epsilon: float = 0.1,
    n_estimators: int = 50,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> RandomSurvivalForestModel:
    _require_sksurv()
    x_train = np.asarray(x_train, dtype=float)
    time_train = np.asarray(time_train, dtype=float)
    event_train = np.asarray(event_train, dtype=bool)
    n_samples = x_train.shape[0]
    n_features = x_train.shape[1]
    y_train = Surv.from_arrays(event=event_train, time=time_train)
    subset_size = max(1, int(math.ceil(math.sqrt(n_features))))
    rng = np.random.default_rng(int(random_state))

    feature_score_vec = _map_feature_weights(feature_names, feature_scores, default=0.0)
    uniform_feature_prob = np.full(n_features, 1.0 / max(n_features, 1), dtype=float)

    if group_assignments and group_scores:
        groups: dict[str, list[int]] = {}
        for idx, feature_name in enumerate(feature_names):
            group_name = group_assignments.get(feature_name, feature_name)
            groups.setdefault(group_name, []).append(idx)

        group_names = sorted(groups)
        group_score_vec = np.asarray([float(group_scores.get(name, 0.0)) for name in group_names], dtype=float)
        group_prob = (1.0 - float(epsilon)) * _normalize_positive(group_score_vec) + float(epsilon) * (
            np.full(len(group_names), 1.0 / max(len(group_names), 1), dtype=float)
        )

        def sample_features() -> np.ndarray:
            chosen: list[int] = []
            while len(chosen) < min(subset_size, n_features):
                group_idx = int(rng.choice(len(group_names), p=group_prob))
                members = groups[group_names[group_idx]]
                remaining = [idx for idx in members if idx not in chosen]
                if not remaining:
                    remaining = [idx for idx in range(n_features) if idx not in chosen]
                    if not remaining:
                        break
                if feature_scores:
                    local_scores = np.asarray([feature_score_vec[idx] for idx in remaining], dtype=float)
                    local_prob = _normalize_positive(local_scores)
                    picked = int(rng.choice(remaining, p=local_prob))
                else:
                    picked = int(rng.choice(remaining))
                chosen.append(picked)
            return np.sort(np.asarray(chosen, dtype=int))

    else:
        feature_prob = (1.0 - float(epsilon)) * _normalize_positive(feature_score_vec) + float(epsilon) * uniform_feature_prob

        def sample_features() -> np.ndarray:
            return np.sort(
                rng.choice(n_features, size=min(subset_size, n_features), replace=False, p=feature_prob).astype(int)
            )

    members: list[_ForestMember] = []
    inclusion_counts = np.zeros(n_features, dtype=float)
    for _ in range(int(n_estimators)):
        if per_tree_feature_scores_fn is not None:
            inbag_idx = None
            x_inbag = None
            event_inbag = None
            time_inbag = None
            for _retry in range(256):
                candidate_idx = rng.choice(n_samples, size=n_samples, replace=True).astype(int)
                candidate_event = event_train[candidate_idx]
                if np.count_nonzero(candidate_event.astype(int)) > 0:
                    inbag_idx = candidate_idx
                    event_inbag = candidate_event
                    time_inbag = time_train[candidate_idx]
                    x_inbag = x_train[candidate_idx]
                    break
            if inbag_idx is None or x_inbag is None or event_inbag is None or time_inbag is None:
                raise ValueError("Unable to draw an in-bag bootstrap sample containing at least one event.")

            y_inbag = Surv.from_arrays(event=event_inbag, time=time_inbag)
            x_fit = x_inbag
            signature = inspect.signature(per_tree_feature_scores_fn)
            positional_params = [
                param
                for param in signature.parameters.values()
                if param.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.VAR_POSITIONAL,
                )
            ]
            if any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in positional_params) or len(positional_params) >= 4:
                tree_feature_scores = per_tree_feature_scores_fn(x_inbag, time_inbag, event_inbag.astype(int), feature_names)
            else:
                tree_feature_scores = per_tree_feature_scores_fn(x_inbag, event_inbag.astype(int), feature_names)
            tree_feature_score_vec = _map_feature_weights(feature_names, tree_feature_scores, default=0.0)
            tree_feature_prob = _normalize_positive(tree_feature_score_vec)
            positive_idx = np.flatnonzero(tree_feature_prob > 0.0)
            target_size = min(subset_size, n_features)
            if positive_idx.size == 0:
                feature_idx = np.sort(
                    rng.choice(n_features, size=target_size, replace=False, p=uniform_feature_prob).astype(int)
                )
            elif positive_idx.size <= target_size:
                feature_idx = np.sort(positive_idx.astype(int))
            else:
                local_prob = _normalize_positive(tree_feature_prob[positive_idx])
                feature_idx = np.sort(
                    rng.choice(positive_idx, size=target_size, replace=False, p=local_prob).astype(int)
                )
        else:
            feature_idx = sample_features()
        inclusion_counts[feature_idx] += 1.0
        model = RandomSurvivalForest(
            n_estimators=1,
            max_features=len(feature_idx),
            min_samples_split=int(min_samples_split),
            min_samples_leaf=int(min_samples_leaf),
            bootstrap=False if per_tree_feature_scores_fn is not None else True,
            n_jobs=1,
            random_state=int(rng.integers(0, 2**32 - 1)),
        )
        if per_tree_feature_scores_fn is not None:
            model.fit(x_fit[:, feature_idx], y_inbag)
        else:
            model.fit(x_train[:, feature_idx], y_train)
        members.append(_ForestMember(model=model, feature_idx=feature_idx))

    importance = inclusion_counts / max(float(np.sum(inclusion_counts)), 1.0)
    return RandomSurvivalForestModel(members, feature_names, importance)


def fit_knowledge_random_survival_forest(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    feature_scores: dict[str, float],
    epsilon: float = 0.1,
    n_estimators: int = 50,
    min_samples_split: int = 10,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> RandomSurvivalForestModel:
    return fit_weighted_random_survival_forest(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        feature_names=feature_names,
        feature_scores=feature_scores,
        group_assignments=None,
        group_scores=None,
        epsilon=epsilon,
        n_estimators=n_estimators,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )

# Backward-compatibility alias for older code paths.
fit_slanted_random_survival_forest = fit_weighted_random_survival_forest
