from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    name: str
    total_samples: int
    train_size: int
    n_features: int
    n_active: int
    covariate_kind: str
    inactive_beta_mode: str


@dataclass
class Dataset:
    x: np.ndarray
    time: np.ndarray
    event: np.ndarray
    beta_true: np.ndarray
    support: np.ndarray
    ground_truth_score: np.ndarray


@dataclass(frozen=True)
class PriorSpec:
    name: str
    uses_uncertainty: bool
    kind: str  # float_score | rank


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # cox | aft
    weighted: bool
    conflict_adaptive: bool = False


@dataclass
class ExperimentRecord:
    seed: int
    repeat: int
    scenario: str
    total_samples: int
    n_features: int
    n_active: int
    covariate_kind: str
    inactive_beta_mode: str
    prior_name: str
    rho: str
    model_name: str
    l1_ratio: float
    best_lambda: float
    cindex_ipcw: float
    ibs: float
    n_train: int
    n_test: int
    censoring_rate: float


RAW_FIELDNAMES = [field.name for field in ExperimentRecord.__dataclass_fields__.values()]
