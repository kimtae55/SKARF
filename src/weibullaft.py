from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import WeibullAFTFitter
from lifelines.exceptions import ConvergenceError, ConvergenceWarning


class WeibullAFTModel:
    def __init__(
        self,
        model: WeibullAFTFitter,
        feature_names: list[str],
        penalty_weights: np.ndarray | None = None,
        time_scale: float = 1.0,
    ) -> None:
        self.family = "aft"
        self.model = model
        self.feature_names = feature_names
        self.penalty_weights = penalty_weights
        self.time_scale = float(max(time_scale, 1e-12))

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x, columns=self.feature_names)
        median = self.model.predict_median(df).to_numpy().reshape(-1) * self.time_scale
        return -median

    def predict_survival(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x, columns=self.feature_names)
        scaled_times = np.asarray(times, dtype=float) / self.time_scale
        surv_df = self.model.predict_survival_function(df, times=scaled_times)
        return surv_df.T.to_numpy(dtype=float)

    def feature_importance(self) -> np.ndarray:
        params = self.model.params_
        lambda_params = params.xs("lambda_")
        return np.asarray([abs(float(lambda_params.get(name, 0.0))) for name in self.feature_names], dtype=float)


def fit_weibullaft_model(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    lam: float,
    l1_ratio: float,
    penalty_weights: np.ndarray,
    feature_names: list[str],
    weighted: bool,
) -> WeibullAFTModel:
    time_train = np.asarray(time_train, dtype=float)
    event_train = np.asarray(event_train, dtype=bool)
    time_scale = float(max(np.median(time_train), 1.0))

    df = pd.DataFrame(x_train, columns=feature_names)
    df["time"] = time_train / time_scale
    df["event"] = event_train

    penalizer: float | np.ndarray = float(lam)
    if weighted:
        # AFT fits are much less numerically stable than Cox fits when some
        # feature-specific penalties approach zero. Keep a modest floor so
        # knowledge weighting remains active without creating effectively
        # unpenalized coordinates that prevent convergence.
        base_weights = np.maximum(np.asarray(penalty_weights, dtype=float), 0.1)
        penalizer = float(lam) * np.concatenate([base_weights, np.array([0.0])])

    methods = [None, "SLSQP"]
    last_error: Exception | None = None
    for method in methods:
        model = WeibullAFTFitter(penalizer=penalizer, l1_ratio=float(l1_ratio))
        if method is not None:
            model._scipy_fit_method = method
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
                    model.fit(df, duration_col="time", event_col="event", show_progress=False)
            return WeibullAFTModel(
                model=model,
                feature_names=feature_names,
                penalty_weights=penalty_weights,
                time_scale=time_scale,
            )
        except ConvergenceError as exc:
            last_error = exc
            continue
    assert last_error is not None
    raise last_error
