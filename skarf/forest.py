"""Public survival-forest API: native RSF and cross-validated additive SKARF.

Both fitted objects offer ``predict_risk`` and ``predict_survival(X, times)``.
SKARF uses the same log-rank tree split rule for either empirical weighting
method; Cox or log-rank tests only change candidate-variable probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted
from sksurv.ensemble import RandomSurvivalForest
from sksurv.functions import StepFunction
from sksurv.metrics import concordance_index_censored, integrated_brier_score
from sksurv.util import Surv

from skarf.empirical import empirical_scores
from skarf.nodewise import fit_nodewise_forest


DEFAULT_LAMBDA_GRID = (0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


class RSFModel(RandomSurvivalForest):
    """Standard scikit-survival RSF with paper-facing prediction aliases."""

    def predict_risk(self, X):
        """Return ensemble risk scores."""
        return self.predict(X)

    def predict_survival(self, X, times):
        """Return survival probabilities at requested times, one row per patient."""
        grid = np.asarray(times, dtype=float)
        if grid.ndim != 1 or not np.isfinite(grid).all() or (grid < 0).any():
            raise ValueError("times must be a finite nonnegative vector")
        curves = self.predict_survival_function(X)
        result = np.empty((len(curves), len(grid)), dtype=float)
        for row, curve in enumerate(curves):
            indices = np.searchsorted(curve.x, grid, side="right") - 1
            result[row] = np.where(indices >= 0, curve.y[np.maximum(indices, 0)], 1.0)
        return result


def fit_random_survival_forest(
    x_train, time_train, event_train, feature_names, *, n_estimators=50,
    min_samples_split=10, min_samples_leaf=5, max_features="sqrt", random_state=42,
) -> RSFModel:
    """Fit a conventional, uniformly sampled random survival forest."""
    x = np.asarray(x_train, dtype=float)
    if x.ndim != 2 or len(feature_names) != x.shape[1]:
        raise ValueError("feature_names must match columns of x_train")
    y = Surv.from_arrays(np.asarray(event_train, dtype=bool), np.asarray(time_train, dtype=float))
    model = RSFModel(
        n_estimators=n_estimators, min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf, max_features=max_features,
        random_state=random_state,
    )
    return model.fit(x, y)


class SKARF(BaseEstimator):
    """Knowledge-augmented random survival forest.

    ``fit(X, y)`` takes the same numeric matrix and structured survival target
    as scikit-survival's RandomSurvivalForest. Knowledge scores are fixed across
    trees; empirical scores use each tree's in-bag observations. Every node
    samples candidate variables from the additive proposal distribution, then
    uses the ordinary survival log-rank split criterion. Set
    ``empirical_method='cox'`` for univariate Cox score tests on continuous
    columns; categorical columns retain multigroup log-rank tests. The default
    remains ``empirical_method='logrank', pvalue_adjustment='bh'``. Unless a
    fixed ``lambda_weight`` is supplied, five-fold training-only CV selects
    lambda from ``lambda_grid`` by mean C-index, then mean IBS to break ties.
    """

    def __init__(
        self, knowledge_scores=None, *, feature_names=None, categorical_features=None,
        empirical_method="logrank", pvalue_adjustment="bh",
        n_estimators=50, max_features="sqrt",
        min_samples_split=10, min_samples_leaf=5, lambda_grid=DEFAULT_LAMBDA_GRID,
        lambda_weight=None,
        cv=5, random_state=42, epsilon=1e-12,
    ):
        self.knowledge_scores = knowledge_scores
        self.feature_names = feature_names
        self.categorical_features = categorical_features
        self.empirical_method = empirical_method
        self.pvalue_adjustment = pvalue_adjustment
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.lambda_grid = lambda_grid
        self.lambda_weight = lambda_weight
        self.cv = cv
        self.random_state = random_state
        self.epsilon = epsilon

    def _inputs(self, X, y=None, *, fitting=False):
        names = list(X.columns) if hasattr(X, "columns") else None
        matrix = np.asarray(X, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
            raise ValueError("X must be a finite two-dimensional numeric matrix")
        if not fitting and matrix.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted model")
        if fitting:
            if len(matrix) < 2:
                raise ValueError("At least two training observations are required")
            if names is not None and self.feature_names is not None and names != list(self.feature_names):
                raise ValueError("feature_names must match DataFrame columns")
            feature_names = names or (list(self.feature_names) if self.feature_names is not None else [f"x{j}" for j in range(matrix.shape[1])])
            if len(feature_names) != matrix.shape[1]:
                raise ValueError("feature_names must contain one name per column")
            if len(set(feature_names)) != len(feature_names):
                raise ValueError("Feature names must be unique")
            if y is None or not getattr(y, "dtype", None) or not y.dtype.names or len(y.dtype.names) != 2:
                raise ValueError("y must be a structured array with event and time fields")
            event = np.asarray(y[y.dtype.names[0]], dtype=bool)
            time = np.asarray(y[y.dtype.names[1]], dtype=float)
            if len(event) != len(matrix) or len(time) != len(matrix) or not np.isfinite(time).all() or (time < 0).any() or not event.any():
                raise ValueError("y must contain valid times and at least one observed event")
            return matrix, feature_names, time, event
        if names is not None and names != list(self.feature_names_in_):
            raise ValueError("DataFrame columns must match fitted feature names and order")
        return matrix

    def _knowledge(self, names):
        source = self.knowledge_scores
        if hasattr(source, "scores"):
            source = source.scores
        if source is None:
            values = np.zeros(len(names))
        elif isinstance(source, Mapping):
            if source and not any(name in source for name in names):
                raise ValueError("No knowledge-score feature names match X columns")
            values = np.array([source.get(name, 0.0) for name in names], dtype=float)
        else:
            values = np.asarray(source, dtype=float)
        if values.shape != (len(names),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("knowledge_scores must be finite nonnegative values for each feature")
        maximum = values.max(initial=0.0)
        return values / (maximum + self.epsilon) if maximum > 0 else values

    def _categorical_mask(self, names):
        if self.categorical_features is None:
            return None
        requested = self.categorical_features
        if isinstance(requested, (str, Integral)):
            requested = (requested,)
        mask = np.zeros(len(names), dtype=bool)
        for item in requested:
            if isinstance(item, Integral) and not isinstance(item, bool):
                index = int(item)
                if not 0 <= index < len(names):
                    raise ValueError(f"categorical feature index out of range: {index}")
            else:
                if item not in names:
                    raise ValueError(f"unknown categorical feature: {item}")
                index = names.index(item)
            mask[index] = True
        return mask

    def _fit_forest(self, x, time, event, names, knowledge, mixing, seed, categorical_mask):
        def per_tree(inbag_x, inbag_time, inbag_event, _names):
            return empirical_scores(
                inbag_x, inbag_time, inbag_event, method=self.empirical_method,
                adjustment=self.pvalue_adjustment, categorical_mask=categorical_mask,
                epsilon=self.epsilon,
            ) + mixing * knowledge

        candidate_features = None if self.max_features == "sqrt" else self.max_features
        return fit_nodewise_forest(
            x, time, event, names, n_estimators=self.n_estimators,
            candidate_features=candidate_features, random_state=seed,
            bootstrap_random_state=seed, per_tree_feature_scores_fn=per_tree,
            epsilon=0.0, min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
        )

    @staticmethod
    def _validation_ibs(forest, x_val, y_train, y_val):
        # The IPCW estimator requires validation times within training follow-up.
        train_time = np.asarray(y_train[y_train.dtype.names[1]], dtype=float)
        val_time = np.asarray(y_val[y_val.dtype.names[1]], dtype=float)
        lower = max(float(train_time.min()), float(val_time.min()))
        upper = min(float(train_time.max()), float(val_time.max()))
        if upper <= lower:
            return float("inf")
        times = np.linspace(lower + 1e-8, upper - 1e-8, 25)
        if times[-1] <= times[0]:
            return float("inf")
        try:
            curves = np.exp(-forest.predict_cumulative_hazard(x_val, times))
            return float(integrated_brier_score(y_train, y_val, curves, times))
        except ValueError:
            return float("inf")

    def fit(self, X, y):
        """Fit SKARF and, by default, select lambda using training-only CV."""
        x, names, time, event = self._inputs(X, y, fitting=True)
        if self.empirical_method not in {"logrank", "cox"}:
            raise ValueError("empirical_method must be 'logrank' or 'cox'")
        if self.pvalue_adjustment not in {"bh", "none"}:
            raise ValueError("pvalue_adjustment must be 'bh' or 'none'")
        if self.lambda_weight is None:
            if not isinstance(self.cv, int) or self.cv < 2 or self.cv > min(int(event.sum()), int((~event).sum())):
                raise ValueError("cv must be at least 2 and no larger than either event stratum")
            grid = tuple(float(v) for v in self.lambda_grid)
            if not grid or any(not np.isfinite(v) or v < 0 for v in grid):
                raise ValueError("lambda_grid must contain finite nonnegative values")
        else:
            fixed = float(self.lambda_weight)
            if not np.isfinite(fixed) or fixed < 0:
                raise ValueError("lambda_weight must be finite and nonnegative")
            grid = ()
        knowledge = self._knowledge(names)
        categorical_mask = self._categorical_mask(names)
        splits = (list(StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state).split(x, event))
                  if self.lambda_weight is None else [])
        scores = []
        for mixing in grid:
            c_values, ibs_values = [], []
            for fold, (train, validation) in enumerate(splits):
                forest = self._fit_forest(x[train], time[train], event[train], names, knowledge,
                                          mixing, int(self.random_state) + fold, categorical_mask)
                risk = forest.predict_risk(x[validation])
                c_values.append(float(concordance_index_censored(event[validation], time[validation], risk)[0]))
                ibs_values.append(self._validation_ibs(forest, x[validation], y[train], y[validation]))
            scores.append({"lambda": mixing, "mean_c_index": float(np.mean(c_values)),
                           "mean_ibs": float(np.mean(ibs_values)), "fold_c_index": c_values,
                           "fold_ibs": ibs_values})
        self.lambda_ = (max(scores, key=lambda row: (row["mean_c_index"], -row["mean_ibs"], -row["lambda"]))["lambda"]
                        if self.lambda_weight is None else fixed)
        self.cv_results_ = scores
        self.knowledge_scores_ = knowledge
        self.categorical_mask_ = categorical_mask
        self.feature_names_in_ = np.asarray(names, dtype=object)
        self.n_features_in_ = len(names)
        self.forest_ = self._fit_forest(x, time, event, names, knowledge, self.lambda_,
                                       int(self.random_state), categorical_mask)
        self.unique_times_ = self.forest_.unique_times_
        self.event_times_ = self.forest_.event_times_
        return self

    def predict(self, X):
        """Return ensemble survival risk scores."""
        check_is_fitted(self, "forest_")
        return self.forest_.predict_risk(self._inputs(X))

    def predict_risk(self, X):
        """Alias of :meth:`predict` for manuscript pseudocode."""
        return self.predict(X)

    def predict_survival(self, X, times):
        """Return ensemble survival probabilities at requested times."""
        check_is_fitted(self, "forest_")
        return np.exp(-self.forest_.predict_cumulative_hazard(self._inputs(X), times))

    def predict_cumulative_hazard_function(self, X, return_array=False):
        """Return Nelson--Aalen ensemble cumulative hazard functions."""
        check_is_fitted(self, "forest_")
        values = self.forest_.predict_cumulative_hazard(self._inputs(X))
        if return_array:
            return values
        return np.array([StepFunction(self.unique_times_, row) for row in values], dtype=object)

    def predict_survival_function(self, X, return_array=False):
        """Return survival functions on the fitted training-time grid."""
        check_is_fitted(self, "forest_")
        values = np.exp(-self.forest_.predict_cumulative_hazard(self._inputs(X)))
        if return_array:
            return values
        return np.array([StepFunction(self.unique_times_, row) for row in values], dtype=object)

    def score(self, X, y):
        """Return the concordance index on right-censored outcomes."""
        check_is_fitted(self, "forest_")
        return float(concordance_index_censored(
            np.asarray(y[y.dtype.names[0]], dtype=bool),
            np.asarray(y[y.dtype.names[1]], dtype=float), self.predict(X),
        )[0])


def fit_knowledge_random_survival_forest(
    x_train, time_train, event_train, feature_names, feature_scores, *,
    lambda_weight=None, lambda_grid=DEFAULT_LAMBDA_GRID, cv=5,
    empirical_method="logrank", pvalue_adjustment="bh", categorical_features=None,
    n_estimators=50, min_samples_split=10, min_samples_leaf=5,
    max_features="sqrt", random_state=42,
) -> SKARF:
    """Fit additive SKARF; tune lambda by CV unless a selected value is given.

    ``lambda_weight`` is for a value selected outside this helper using only
    training data. Leaving it unset performs the five-fold search internally.
    """
    x = np.asarray(x_train, dtype=float)
    if x.ndim != 2 or len(feature_names) != x.shape[1]:
        raise ValueError("feature_names must match columns of x_train")
    y = Surv.from_arrays(np.asarray(event_train, dtype=bool), np.asarray(time_train, dtype=float))
    model = SKARF(
        knowledge_scores=feature_scores, feature_names=list(feature_names),
        categorical_features=categorical_features, empirical_method=empirical_method,
        pvalue_adjustment=pvalue_adjustment, n_estimators=n_estimators,
        min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
        max_features=max_features, lambda_grid=lambda_grid,
        lambda_weight=lambda_weight, cv=cv, random_state=random_state,
    )
    return model.fit(x, y)
