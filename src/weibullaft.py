from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import WeibullAFTFitter
from lifelines.exceptions import ConvergenceWarning


class WeibullAFTModel:
    def __init__(self, model: WeibullAFTFitter, feature_names: list[str], penalty_weights: np.ndarray | None = None) -> None:
        self.family = "aft"
        self.model = model
        self.feature_names = feature_names
        self.penalty_weights = penalty_weights

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x, columns=self.feature_names)
        median = self.model.predict_median(df).to_numpy().reshape(-1)
        return -median

    def predict_survival(self, x: np.ndarray, times: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(x, columns=self.feature_names)
        surv_df = self.model.predict_survival_function(df, times=times)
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
    penalty_weights: np.ndarray,
    feature_names: list[str],
    weighted: bool,
) -> WeibullAFTModel:
    df = pd.DataFrame(x_train, columns=feature_names)
    df["time"] = np.asarray(time_train, dtype=float)
    df["event"] = np.asarray(event_train, dtype=bool)

    penalizer: float | np.ndarray = float(lam)
    if weighted:
        base_weights = np.asarray(penalty_weights, dtype=float)
        penalizer = float(lam) * np.concatenate([base_weights, np.array([0.0])])

    model = WeibullAFTFitter(penalizer=penalizer, l1_ratio=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            model.fit(df, duration_col="time", event_col="event", show_progress=False)
    return WeibullAFTModel(model=model, feature_names=feature_names, penalty_weights=penalty_weights)
