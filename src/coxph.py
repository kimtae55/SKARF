from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning


class CoxPHModel:
    def __init__(self, model: CoxPHFitter, feature_names: list[str], penalty_weights: np.ndarray | None = None) -> None:
        self.family = "cox"
        self.model = model
        self.feature_names = feature_names
        self.penalty_weights = penalty_weights

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x, columns=self.feature_names)
        risk = self.model.predict_partial_hazard(df).to_numpy().reshape(-1)
        return np.log(np.maximum(risk, 1e-12))

    def predict_survival(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x, columns=self.feature_names)
        surv_df = self.model.predict_survival_function(df, times=times)
        return surv_df.T.to_numpy(dtype=float)

    def feature_importance(self) -> np.ndarray:
        params = self.model.params_
        return np.asarray([abs(float(params.get(name, 0.0))) for name in self.feature_names], dtype=float)


def _fit_raw_coxph(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    penalizer: float | np.ndarray,
    l1_ratio: float,
    feature_names: list[str],
) -> CoxPHFitter:
    df = pd.DataFrame(x_train, columns=feature_names)
    df["time"] = np.asarray(time_train, dtype=float)
    df["event"] = np.asarray(event_train, dtype=bool)

    model = CoxPHFitter(penalizer=penalizer, l1_ratio=float(l1_ratio))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            model.fit(df, duration_col="time", event_col="event", show_progress=False)
    return model


def _adaptive_lasso_weights_from_model(
    model: CoxPHFitter,
    feature_names: list[str],
    eps: float = 1e-4,
) -> np.ndarray:
    params = model.params_
    coef = np.asarray([abs(float(params.get(name, 0.0))) for name in feature_names], dtype=float)
    weights = 1.0 / np.maximum(coef, float(eps))
    mean_weight = float(np.mean(weights))
    if np.isfinite(mean_weight) and mean_weight > 0.0:
        weights = weights / mean_weight
    return weights


def fit_coxph_model(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    lam: float,
    l1_ratio: float,
    penalty_weights: np.ndarray,
    feature_names: list[str],
    weighted: bool,
) -> CoxPHModel:
    penalizer: float | np.ndarray = float(lam)
    if weighted:
        penalizer = float(lam) * np.asarray(penalty_weights, dtype=float)

    model = _fit_raw_coxph(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=penalizer,
        l1_ratio=float(l1_ratio),
        feature_names=feature_names,
    )
    return CoxPHModel(model=model, feature_names=feature_names, penalty_weights=penalty_weights)


def fit_coxph_adaptive_lasso_model(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    lam: float,
    feature_names: list[str],
) -> CoxPHModel:
    ridge_model = _fit_raw_coxph(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        penalizer=float(lam),
        l1_ratio=0.0,
        feature_names=feature_names,
    )
    adaptive_weights = _adaptive_lasso_weights_from_model(ridge_model, feature_names)
    return fit_coxph_model(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        lam=float(lam),
        l1_ratio=1.0,
        penalty_weights=adaptive_weights,
        feature_names=feature_names,
        weighted=True,
    )
