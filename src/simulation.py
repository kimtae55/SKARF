#!/usr/bin/env python3
"""Scenario-based oracle simulation for knowledge-guided survival modeling.

This benchmark evaluates:
1) Multiple dimensional regimes via grids over training n and p.
2) Score-based prior perturbations over multiple reliability levels.
3) Multiple penalty types via l1-ratio grids (ridge / elastic-net / lasso).
4) Two model families: Cox PH and survival forests.

Survival times are generated from a Cox proportional hazards model with a
constant baseline hazard.

Common local runs:
1) Full local experiment:
   python src/simulation.py

2) Rebuild summary CSV from an existing raw CSV:
   python src/simulation.py --summary-only

3) Rebuild summary figures from an existing summary or raw CSV:
   python src/simulation.py --plot-only

4) Generate only the representative data-overview figure:
   python src/simulation.py --data-overview-only

Shard/HPC workflow:
1) Submit a Slurm array for the full default experiment:
   ./submit_simulation_array.sh 200 --inactive-beta-modes sparse,noisy --n-grid 100,200,300,500 --total-samples 1000 --p-grid 70,100,200,300,500,1000 --s-grid 11 --models cox_lasso,cox_adaptive_lasso,cox_weighted,survival_forest,survival_forest_weighted --rho-list 1.0,0.9,0.7,0.5 --l1-ratio-grid 0.0,0.5,1.0 --lam-grid 0.001,0.01,0.1,0.5,1,5,10 --cv-folds 5 --n-repeats 10 --seed 42 --alpha 3.0 --baseline-hazard 0.001 --censoring-hazard 0.002 --noise-kind uniform --ibs-num-times 15

   2) Merge shard CSVs and rebuild final outputs after jobs complete:
   sbatch slurm/finalize_simulation_results.sbatch /scratch/$USER/KASurv/results/simulation_run_YYYYMMDD_HHMMSS

How sharding works:
- The full outer loop is the Cartesian product of (repeat, scenario).
- shard-count is the number of partitions of that outer loop.
- shard-index selects one partition in [0, shard-count).
- Each shard still runs all requested models / l1-ratios / priors for its assigned
  (repeat, scenario) work items.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from augment import (
    build_prior_specs,
    generate_prior_values,
    prior_to_penalty_weights,
)
from sim_types import Dataset, ExperimentRecord, ModelSpec, PriorSpec, RAW_FIELDNAMES, Scenario


class ProgressTracker:
    def __init__(self, total: int, enabled: bool = True) -> None:
        self.total = max(1, int(total))
        self.done = 0
        self.enabled = enabled

    def update(self, n: int = 1) -> None:
        if not self.enabled:
            return
        self.done = min(self.total, self.done + int(n))
        frac = self.done / self.total
        width = 24
        filled = int(width * frac)
        bar = "[" + ("#" * filled) + ("." * (width - filled)) + "]"
        print(f"\rRun {bar} {self.done}/{self.total}", end="", flush=True)

    def close(self) -> None:
        if self.enabled:
            print("", flush=True)


def build_work_items(
    scenarios: Sequence[Scenario],
    repeat_seeds: Sequence[int],
    shard_index: int = 0,
    shard_count: int = 1,
) -> List[Tuple[int, int, Scenario]]:
    if shard_count < 1:
        raise ValueError("shard-count must be >= 1")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError("shard-index must satisfy 0 <= shard-index < shard-count")

    items: List[Tuple[int, int, Scenario]] = []
    flat_idx = 0
    for rep_idx, rep_seed in enumerate(repeat_seeds):
        for scenario in scenarios:
            if flat_idx % shard_count == shard_index:
                items.append((rep_idx, int(rep_seed), scenario))
            flat_idx += 1
    return items


def append_record_csv(record: ExperimentRecord, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = (not output_path.exists()) or output_path.stat().st_size == 0
    with output_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDNAMES)
        if needs_header:
            writer.writeheader()
        writer.writerow(asdict(record))


def initialize_raw_csv(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDNAMES)
        writer.writeheader()


def parse_int_list(value: str) -> List[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def parse_float_list(value: str) -> List[float]:
    return [float(v.strip()) for v in value.split(",") if v.strip()]


def parse_name_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_inactive_beta_modes(value: str) -> List[str]:
    alias = {"zero": "sparse", "sparse": "sparse", "noisy": "noisy"}
    modes: List[str] = []
    for token in parse_name_list(value):
        key = token.lower()
        if key not in alias:
            raise ValueError(f"Unsupported inactive-beta mode: {token}")
        mode = alias[key]
        if mode not in modes:
            modes.append(mode)
    if not modes:
        raise ValueError("At least one inactive-beta mode must be provided.")
    return modes


def make_feature_names(p: int) -> List[str]:
    return [f"x{j}" for j in range(p)]


def sample_uniform_censoring(
    rng: np.random.Generator,
    event_time: np.ndarray,
    target_censoring: float,
    max_iter: int = 40,
) -> np.ndarray:
    target = float(np.clip(target_censoring, 1e-3, 0.95))
    lo = 1e-8
    hi = max(float(np.max(event_time)), lo * 10.0)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        censor = rng.uniform(0.0, mid, size=event_time.shape[0])
        censor_rate = float(np.mean(event_time > censor))
        if censor_rate > target:
            lo = mid
        else:
            hi = mid
    upper = 0.5 * (lo + hi)
    return rng.uniform(0.0, upper, size=event_time.shape[0])


def generate_mixed_feature_design(
    rng: np.random.Generator,
    scenario: Scenario,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Stable sparse mixed-feature design:
    # the final 11 columns are always the active block, with 5 binary
    # categorical variables followed by 6 Gaussian numerical variables.
    # Inactive coefficients are controlled by scenario.inactive_beta_mode:
    #   - sparse: all inactive coefficients are exactly 0
    #   - noisy: inactive coefficients are sampled from Unif(-0.01, 0.01)
    n_total = scenario.total_samples
    p = scenario.n_features
    if p < 11:
        raise ValueError("This simulation setup requires n_features >= 11.")

    cat_start = p - 11
    num_start = p - 6

    x = rng.normal(loc=0.0, scale=1.0, size=(n_total, p))

    # Five binary categorical covariates occupying the first half of the active block.
    binary_probs = [0.25, 0.35, 0.50, 0.65, 0.75]
    for offset in range(5):
        idx = cat_start + offset
        x[:, idx] = rng.binomial(1, binary_probs[offset], size=n_total).astype(float)

    beta = np.zeros(p, dtype=float)
    eta = np.zeros(n_total, dtype=float)

    inactive_mode = scenario.inactive_beta_mode
    if inactive_mode == "sparse":
        inactive_beta = np.zeros(cat_start, dtype=float)
    elif inactive_mode == "noisy":
        inactive_beta = rng.uniform(-0.01, 0.01, size=cat_start)
    else:
        raise ValueError(f"Unsupported inactive-beta mode: {inactive_mode}")

    if cat_start > 0:
        beta[:cat_start] = inactive_beta
        eta += x[:, :cat_start] @ inactive_beta

    categorical_effects = np.asarray([0.35, 0.50, 0.70, -0.45, -0.60], dtype=float)
    # Important predictors are exactly the final 11 columns:
    #   - the first 5 within that block are categorical actives
    #   - the final 6 within that block are numerical actives
    #
    # Significant categorical effects for the last 11-feature block:
    # cat 1: +0.35
    # cat 2: +0.50
    # cat 3: +0.70
    # cat 4: -0.45
    # cat 5: -0.60
    for offset, coef in enumerate(categorical_effects):
        idx = cat_start + offset
        beta[idx] = coef
        eta += coef * x[:, idx]

    numerical_effects = np.asarray([0.60, 0.45, 0.30, -0.60, -0.45, -0.30], dtype=float)
    # Significant numerical effects for the last 6 columns:
    # num 1: +0.60
    # num 2: +0.45
    # num 3: +0.30
    # num 4: -0.60
    # num 5: -0.45
    # num 6: -0.30
    for offset, coef in enumerate(numerical_effects):
        idx = num_start + offset
        beta[idx] = coef
        eta += coef * x[:, idx]

    support = np.arange(cat_start, p, dtype=int)
    ground_truth_score = np.abs(beta)
    ground_truth_score = ground_truth_score / max(float(np.max(ground_truth_score)), 1e-12)
    return x, eta, beta, support, ground_truth_score


def generate_survival_components(
    rng: np.random.Generator,
    scenario: Scenario,
    baseline_hazard: float,
    censoring_hazard: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, linear_predictor, beta_true, support, ground_truth_score = generate_mixed_feature_design(rng, scenario)
    uniforms = rng.uniform(0.0, 1.0, size=scenario.total_samples)
    event_time = -np.log(np.maximum(uniforms, 1e-12)) / (baseline_hazard * np.exp(linear_predictor))
    censor_time = rng.exponential(scale=1.0 / censoring_hazard, size=scenario.total_samples)
    observed_time = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(bool)
    return x, observed_time, event, beta_true, support, ground_truth_score, event_time, censor_time


def generate_survival_dataset(
    rng: np.random.Generator,
    scenario: Scenario,
    baseline_hazard: float,
    censoring_hazard: float,
) -> Dataset:
    x, observed_time, event, beta_true, support, ground_truth_score, _, _ = generate_survival_components(
        rng,
        scenario,
        baseline_hazard,
        censoring_hazard,
    )
    return Dataset(
        x=x,
        time=observed_time,
        event=event,
        beta_true=beta_true,
        support=support,
        ground_truth_score=ground_truth_score,
    )


def standardize_train_test(x_train: np.ndarray, x_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (x_train - mean) / std, (x_test - mean) / std, mean, std


def make_structured_survival(time: np.ndarray, event: np.ndarray):
    from sksurv.util import Surv

    return Surv.from_arrays(event=np.asarray(event, dtype=bool), time=np.asarray(time, dtype=float))


def censoring_safe_tau(
    time_train: np.ndarray,
    event_train: np.ndarray,
    time_eval: np.ndarray,
) -> Optional[float]:
    from sksurv.nonparametric import CensoringDistributionEstimator

    y_train = make_structured_survival(time_train, event_train)
    estimator = CensoringDistributionEstimator().fit(y_train)
    positive = np.isfinite(estimator.unique_time_) & (np.asarray(estimator.prob_, dtype=float) > 0.0)
    if not np.any(positive):
        return None

    last_positive = float(np.max(np.asarray(estimator.unique_time_, dtype=float)[positive]))
    eval_upper = float(np.max(np.asarray(time_eval, dtype=float)))
    tau = min(last_positive, eval_upper) - 1e-8
    if not np.isfinite(tau):
        return None
    eval_lower = float(np.min(np.asarray(time_eval, dtype=float)))
    if tau <= eval_lower:
        return None
    return tau


def evaluation_time_grid(
    time_train: np.ndarray,
    event_train: np.ndarray,
    time_eval: np.ndarray,
    num_times: int,
) -> np.ndarray:
    event_times = np.asarray(time_train[event_train.astype(bool)], dtype=float)
    time_train = np.asarray(time_train, dtype=float)
    time_eval = np.asarray(time_eval, dtype=float)

    lower = max(float(np.min(time_train)), float(np.min(time_eval)))
    upper = min(float(np.max(time_train)), float(np.max(time_eval)))
    eps = 1e-8
    upper = upper - eps

    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        midpoint = float(np.median(time_eval))
        return np.asarray([max(midpoint, eps)], dtype=float)

    if event_times.size == 0:
        midpoint = 0.5 * (lower + upper)
        return np.asarray([midpoint], dtype=float)

    clipped_events = event_times[(event_times >= lower) & (event_times < upper)]
    if clipped_events.size == 0:
        midpoint = 0.5 * (lower + upper)
        return np.asarray([midpoint], dtype=float)

    qs = np.linspace(0.1, 0.9, num_times)
    grid = np.unique(np.quantile(clipped_events, qs))
    grid = grid[(grid >= lower) & (grid < upper)]
    if grid.size == 0:
        midpoint = 0.5 * (lower + upper)
        return np.asarray([midpoint], dtype=float)
    return grid


def build_model_specs(names: Sequence[str]) -> List[ModelSpec]:
    registry = {
        "cox_lasso": ModelSpec(name="cox_lasso", family="cox", weighted=False),
        "cox_adaptive_lasso": ModelSpec(name="cox_adaptive_lasso", family="cox", weighted=False),
        "cox_weighted": ModelSpec(name="cox_weighted", family="cox", weighted=True),
        "survival_forest": ModelSpec(name="survival_forest", family="forest", weighted=False),
        "survival_forest_weighted": ModelSpec(name="survival_forest_weighted", family="forest", weighted=True),
    }
    specs: List[ModelSpec] = []
    for name in names:
        if name not in registry:
            raise ValueError(f"Unsupported model: {name}")
        specs.append(registry[name])
    return specs

def fit_model(
    spec: ModelSpec,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    lam: float,
    l1_ratio: float,
    penalty_weights: np.ndarray,
    feature_names: Sequence[str],
    args: argparse.Namespace,
):
    from coxph import fit_coxph_adaptive_lasso_model, fit_coxph_model
    from forest import fit_tree_survival_model

    if spec.name == "cox_adaptive_lasso":
        return fit_coxph_adaptive_lasso_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=lam,
            feature_names=list(feature_names),
        )
    if spec.family == "cox":
        return fit_coxph_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=lam,
            l1_ratio=l1_ratio,
            penalty_weights=penalty_weights,
            feature_names=list(feature_names),
            weighted=spec.weighted,
        )
    if spec.family == "forest":
        return fit_tree_survival_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            feature_names=list(feature_names),
            penalty_weights=penalty_weights,
            weighted=spec.weighted,
            random_state=int(args.seed),
        )
    raise ValueError(f"Unsupported family: {spec.family}")


def evaluate_model(
    fitted,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    x_test: np.ndarray,
    time_test: np.ndarray,
    event_test: np.ndarray,
    time_grid: np.ndarray,
) -> Tuple[float, float]:
    from sksurv.metrics import concordance_index_ipcw, integrated_brier_score

    eps = 1e-8
    max_train_time = float(np.max(np.asarray(time_train, dtype=float))) - eps
    time_test = np.asarray(time_test, dtype=float)
    event_test = np.asarray(event_test, dtype=bool)
    # IPCW-based metrics in scikit-survival require test follow-up to lie
    # within the training follow-up range. Apply administrative censoring at
    # the largest training time to keep evaluation well-defined.
    time_test_eval = np.minimum(time_test, max_train_time)
    event_test_eval = event_test & (time_test < max_train_time)
    max_test_time = float(np.max(time_test_eval)) - eps

    y_train = make_structured_survival(time_train, event_train)
    y_test = make_structured_survival(time_test_eval, event_test_eval)
    risk_test = fitted.predict_risk(x_test)
    tau = censoring_safe_tau(time_train, event_train, time_test_eval)

    cindex = float("nan")
    if tau is not None:
        tau = min(float(tau), max_train_time, max_test_time)
        cindex = float(concordance_index_ipcw(y_train, y_test, risk_test, tau=tau)[0])

    ibs = float("nan")
    ibs_times = np.asarray(time_grid, dtype=float)
    upper = min(max_train_time, max_test_time)
    if tau is not None:
        upper = min(upper, float(tau) - eps)
    ibs_times = ibs_times[np.isfinite(ibs_times) & (ibs_times > eps) & (ibs_times < upper)]
    if ibs_times.size > 0:
        try:
            surv_test = fitted.predict_survival(x_test, ibs_times)
            ibs = float(integrated_brier_score(y_train, y_test, surv_test, ibs_times))
        except ValueError as exc:
            message = str(exc)
            match = re.search(r"largest observed time point:\s*([0-9eE+\-.]+)", message)
            if match is None and "follow-up time of test data" not in message:
                raise
            fitted_upper = max_test_time if match is None else float(match.group(1)) - eps
            ibs_times = ibs_times[ibs_times < fitted_upper]
            if ibs_times.size == 0:
                return cindex, float("nan")
            surv_test = fitted.predict_survival(x_test, ibs_times)
            ibs = float(integrated_brier_score(y_train, y_test, surv_test, ibs_times))
    return cindex, ibs


def kfold_indices(n_samples: int, n_folds: int, rng: np.random.Generator) -> List[np.ndarray]:
    perm = rng.permutation(n_samples)
    return [fold.astype(int) for fold in np.array_split(perm, n_folds) if fold.size > 0]


def tune_lambda(
    spec: ModelSpec,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    l1_ratio: float,
    penalty_weights: np.ndarray,
    feature_names: Sequence[str],
    lam_grid: Sequence[float],
    n_folds: int,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> float:
    lam_candidates = candidate_lam_grid(spec, lam_grid)
    folds = kfold_indices(x_train.shape[0], n_folds, rng)
    best_lambda = float(lam_candidates[0])
    best_score = -np.inf

    for lam in lam_candidates:
        scores: List[float] = []
        for fold in folds:
            mask = np.ones(x_train.shape[0], dtype=bool)
            mask[fold] = False
            tr_idx = np.where(mask)[0]
            va_idx = fold
            if tr_idx.size == 0 or va_idx.size == 0:
                continue
            if np.sum(event_train[tr_idx]) == 0 or np.sum(event_train[va_idx]) == 0:
                continue

            x_tr_raw = x_train[tr_idx]
            x_va_raw = x_train[va_idx]
            t_tr = time_train[tr_idx]
            t_va = time_train[va_idx]
            e_tr = event_train[tr_idx]
            e_va = event_train[va_idx]

            x_tr, x_va, _, _ = standardize_train_test(x_tr_raw, x_va_raw)
            time_grid = evaluation_time_grid(t_tr, e_tr, t_va, args.ibs_num_times)
            try:
                fitted = fit_model(spec, x_tr, t_tr, e_tr, float(lam), float(l1_ratio), penalty_weights, feature_names, args)
                cindex, _ = evaluate_model(fitted, x_tr, t_tr, e_tr, x_va, t_va, e_va, time_grid)
            except Exception:
                continue
            if np.isfinite(cindex):
                scores.append(float(cindex))

        if scores:
            mean_score = float(np.mean(scores))
            if mean_score > best_score + 1e-12:
                best_score = mean_score
                best_lambda = float(lam)

    if not np.isfinite(best_score):
        return float(lam_candidates[-1])
    return best_lambda


def build_scenarios(args: argparse.Namespace) -> List[Scenario]:
    train_grid = parse_int_list(args.n_grid)
    p_grid = parse_int_list(args.p_grid)
    s_grid = parse_int_list(args.s_grid)
    inactive_beta_modes = parse_inactive_beta_modes(args.inactive_beta_modes)
    expected_active = 11
    if any(s != expected_active for s in s_grid):
        raise ValueError(
            f"s-grid must equal the fixed active set size {expected_active}."
        )
    scenarios: List[Scenario] = []
    for n_train in train_grid:
        for p in p_grid:
            if p < 11:
                raise ValueError("This Cox PH simulation setup requires p >= 11.")
            if n_train >= args.total_samples:
                continue
            for inactive_beta_mode in inactive_beta_modes:
                name = (
                    f"ntrain{n_train}_N{args.total_samples}_p{p}_s{expected_active}"
                    f"_mixed_block_inactive_{inactive_beta_mode}"
                )
                scenarios.append(
                    Scenario(
                        name=name,
                        total_samples=int(args.total_samples),
                        train_size=int(n_train),
                        n_features=p,
                        n_active=expected_active,
                        inactive_beta_mode=inactive_beta_mode,
                    )
                )
    return scenarios


def make_experiment_record(
    *,
    args: argparse.Namespace,
    rep_idx: int,
    scenario: Scenario,
    prior_name: str,
    rho: str,
    model_name: str,
    l1_ratio: float,
    best_lambda: float,
    cindex_ipcw: float,
    ibs: float,
    n_train: int,
    censoring_rate: float,
) -> ExperimentRecord:
    return ExperimentRecord(
        seed=args.seed,
        repeat=rep_idx,
        scenario=scenario.name,
        total_samples=scenario.total_samples,
        n_features=scenario.n_features,
        n_active=scenario.n_active,
        inactive_beta_mode=scenario.inactive_beta_mode,
        prior_name=prior_name,
        rho=rho,
        model_name=model_name,
        l1_ratio=float(l1_ratio),
        best_lambda=float(best_lambda),
        cindex_ipcw=float(cindex_ipcw),
        ibs=float(ibs),
        n_train=int(n_train),
        n_test=int(scenario.total_samples - n_train),
        censoring_rate=float(censoring_rate),
    )


def exception_brief(exc: Exception) -> str:
    message = " ".join(str(exc).strip().split())
    if len(message) > 240:
        message = message[:237] + "..."
    if not message:
        return type(exc).__name__
    return f"{type(exc).__name__}: {message}"


def candidate_lam_grid(spec: ModelSpec, lam_grid: Sequence[float]) -> List[float]:
    if spec.family == "forest":
        return [1.0]
    return sorted(set(float(lam) for lam in lam_grid))


def fit_model_with_fallback(
    spec: ModelSpec,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    lam: float,
    l1_ratio: float,
    penalty_weights: np.ndarray,
    feature_names: Sequence[str],
    args: argparse.Namespace,
) -> Tuple[object, float]:
    candidates = [float(lam)]
    for candidate in candidate_lam_grid(spec, [lam]):
        if candidate > lam and candidate not in candidates:
            candidates.append(candidate)

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            fitted = fit_model(spec, x_train, time_train, event_train, candidate, float(l1_ratio), penalty_weights, feature_names, args)
            return fitted, float(candidate)
        except Exception as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def print_run_status(
    *,
    scenario: Scenario,
    model_name: str,
    l1_ratio: float,
    used_lambda: float,
    converged: bool,
    prior_name: Optional[str] = None,
    rho: Optional[str] = None,
) -> None:
    parts = [
        f"scenario={scenario.name}",
        f"model={model_name}",
        f"l1_ratio={l1_ratio:.2f}",
        f"lambda={used_lambda:g}",
        f"converged={'yes' if converged else 'no'}",
    ]
    if prior_name is not None:
        parts.insert(2, f"prior={prior_name}")
    if rho is not None:
        parts.insert(3, f"rho={rho}")
    print("[run] " + " ".join(parts), file=sys.stderr, flush=True)

def run_experiment(args: argparse.Namespace, raw_output_path: Optional[Path] = None) -> Tuple[List[ExperimentRecord], Dict[str, object]]:
    model_specs = build_model_specs(parse_name_list(args.models))

    scenarios = build_scenarios(args)
    prior_specs = build_prior_specs()
    rho_values = parse_float_list(args.rho_list)
    lam_grid = sorted(set(parse_float_list(args.lam_grid)))
    l1_ratio_values = sorted(set(parse_float_list(args.l1_ratio_grid)))
    rng_master = np.random.default_rng(args.seed)

    weighted_models = [m for m in model_specs if m.weighted]
    adaptive_models = [m for m in model_specs if "adaptive_lasso" in m.name]
    baseline_models = [m for m in model_specs if (not m.weighted and "adaptive_lasso" not in m.name)]
    baseline_prior = PriorSpec(name="none", uses_uncertainty=False, kind="float_score")

    repeat_seeds = [int(x) for x in rng_master.integers(0, 2**32 - 1, size=args.n_repeats)]
    work_items = build_work_items(
        scenarios,
        repeat_seeds,
        shard_index=int(args.shard_index),
        shard_count=int(args.shard_count),
    )

    total_runs = len(work_items) * (
        len(l1_ratio_values) * (len(baseline_models) + len(weighted_models) * (2 * len(rho_values) + 1))
        + len(adaptive_models)
    )
    progress = ProgressTracker(total_runs, enabled=(not args.no_progress))

    records: List[ExperimentRecord] = []

    try:
        for rep_idx, rep_seed, scenario in work_items:
            rng_rep = np.random.default_rng(rep_seed)
            dataset = generate_survival_dataset(
                rng_rep,
                scenario,
                args.baseline_hazard,
                args.censoring_hazard,
            )
            perm = rng_rep.permutation(scenario.total_samples)
            n_train = max(args.cv_folds + 1, min(int(scenario.train_size), scenario.total_samples - 1))
            train_idx = perm[:n_train]
            test_idx = perm[n_train:]

            x_train_raw = dataset.x[train_idx]
            x_test_raw = dataset.x[test_idx]
            t_train = dataset.time[train_idx]
            t_test = dataset.time[test_idx]
            e_train = dataset.event[train_idx]
            e_test = dataset.event[test_idx]

            if np.sum(e_train) == 0 or np.sum(e_test) == 0:
                continue

            x_train, x_test, _, _ = standardize_train_test(x_train_raw, x_test_raw)
            feature_names = make_feature_names(scenario.n_features)
            time_grid = evaluation_time_grid(t_train, e_train, t_test, args.ibs_num_times)
            censoring_rate = float(1.0 - np.mean(dataset.event.astype(float)))
            for l1_ratio in l1_ratio_values:
                for spec in baseline_models:
                    penalty_weights = np.ones(scenario.n_features, dtype=float)
                    best_lambda = tune_lambda(
                        spec,
                        x_train,
                        t_train,
                        e_train,
                        float(l1_ratio),
                        penalty_weights,
                        feature_names,
                        lam_grid,
                        args.cv_folds,
                        np.random.default_rng(rng_rep.integers(0, 2**32 - 1)),
                        args,
                    )
                    try:
                        fitted, used_lambda = fit_model_with_fallback(
                            spec,
                            x_train,
                            t_train,
                            e_train,
                            best_lambda,
                            float(l1_ratio),
                            penalty_weights,
                            feature_names,
                            args,
                        )
                        cindex, ibs = evaluate_model(fitted, x_train, t_train, e_train, x_test, t_test, e_test, time_grid)
                        record = make_experiment_record(
                            args=args,
                            rep_idx=rep_idx,
                            scenario=scenario,
                            prior_name=baseline_prior.name,
                            rho="na",
                            model_name=spec.name,
                            l1_ratio=float(l1_ratio),
                            best_lambda=used_lambda,
                            cindex_ipcw=cindex,
                            ibs=ibs,
                            n_train=n_train,
                            censoring_rate=censoring_rate,
                        )
                        records.append(record)
                        if raw_output_path is not None:
                            append_record_csv(record, raw_output_path)
                        print_run_status(
                            scenario=scenario,
                            model_name=spec.name,
                            l1_ratio=float(l1_ratio),
                            used_lambda=used_lambda,
                            converged=True,
                        )
                    except Exception:
                        print_run_status(
                            scenario=scenario,
                            model_name=spec.name,
                            l1_ratio=float(l1_ratio),
                            used_lambda=best_lambda,
                            converged=False,
                        )
                    progress.update()

            for spec in adaptive_models:
                penalty_weights = np.ones(scenario.n_features, dtype=float)
                best_lambda = tune_lambda(
                    spec,
                    x_train,
                    t_train,
                    e_train,
                    1.0,
                    penalty_weights,
                    feature_names,
                    lam_grid,
                    args.cv_folds,
                    np.random.default_rng(rng_rep.integers(0, 2**32 - 1)),
                    args,
                )
                try:
                    fitted, used_lambda = fit_model_with_fallback(
                        spec,
                        x_train,
                        t_train,
                        e_train,
                        best_lambda,
                        1.0,
                        penalty_weights,
                        feature_names,
                        args,
                    )
                    cindex, ibs = evaluate_model(fitted, x_train, t_train, e_train, x_test, t_test, e_test, time_grid)
                    record = make_experiment_record(
                        args=args,
                        rep_idx=rep_idx,
                        scenario=scenario,
                        prior_name=baseline_prior.name,
                        rho="na",
                        model_name=spec.name,
                        l1_ratio=1.0,
                        best_lambda=used_lambda,
                        cindex_ipcw=cindex,
                        ibs=ibs,
                        n_train=n_train,
                        censoring_rate=censoring_rate,
                    )
                    records.append(record)
                    if raw_output_path is not None:
                        append_record_csv(record, raw_output_path)
                    print_run_status(
                        scenario=scenario,
                        model_name=spec.name,
                        l1_ratio=1.0,
                        used_lambda=used_lambda,
                        converged=True,
                    )
                except Exception:
                    print_run_status(
                        scenario=scenario,
                        model_name=spec.name,
                        l1_ratio=1.0,
                        used_lambda=best_lambda,
                        converged=False,
                    )
                progress.update()

            for l1_ratio in l1_ratio_values:
                for spec in weighted_models:
                    for prior_spec in prior_specs:
                        prior_rhos = rho_values if prior_spec.uses_uncertainty else [None]
                        for rho in prior_rhos:
                            rho_value = 1.0 if rho is None else float(rho)
                            prior_values = generate_prior_values(
                                dataset.ground_truth_score,
                                rho_value,
                                prior_spec,
                                rng_rep,
                                args.noise_kind,
                            )
                            penalty_weights = prior_to_penalty_weights(prior_values, prior_spec, args.alpha)
                            best_lambda = tune_lambda(
                                spec,
                                x_train,
                                t_train,
                                e_train,
                                float(l1_ratio),
                                penalty_weights,
                                feature_names,
                                lam_grid,
                                args.cv_folds,
                                np.random.default_rng(rng_rep.integers(0, 2**32 - 1)),
                                args,
                            )
                            try:
                                fitted, used_lambda = fit_model_with_fallback(
                                    spec,
                                    x_train,
                                    t_train,
                                    e_train,
                                    best_lambda,
                                    float(l1_ratio),
                                    penalty_weights,
                                    feature_names,
                                    args,
                                )
                                cindex, ibs = evaluate_model(
                                    fitted,
                                    x_train,
                                    t_train,
                                    e_train,
                                    x_test,
                                    t_test,
                                    e_test,
                                    time_grid,
                                )
                                record = make_experiment_record(
                                    args=args,
                                    rep_idx=rep_idx,
                                    scenario=scenario,
                                    prior_name=prior_spec.name,
                                    rho="na" if rho is None else f"{rho_value:.2f}",
                                    model_name=spec.name,
                                    l1_ratio=float(l1_ratio),
                                    best_lambda=used_lambda,
                                    cindex_ipcw=cindex,
                                    ibs=ibs,
                                    n_train=n_train,
                                    censoring_rate=censoring_rate,
                                )
                                records.append(record)
                                if raw_output_path is not None:
                                    append_record_csv(record, raw_output_path)
                                print_run_status(
                                    scenario=scenario,
                                    model_name=spec.name,
                                    l1_ratio=float(l1_ratio),
                                    used_lambda=used_lambda,
                                    converged=True,
                                    prior_name=prior_spec.name,
                                    rho="na" if rho is None else f"{rho_value:.2f}",
                                )
                            except Exception:
                                print_run_status(
                                    scenario=scenario,
                                    model_name=spec.name,
                                    l1_ratio=float(l1_ratio),
                                    used_lambda=best_lambda,
                                    converged=False,
                                    prior_name=prior_spec.name,
                                    rho="na" if rho is None else f"{rho_value:.2f}",
                                )
                            progress.update()
    finally:
        progress.close()

    metadata = {
        "master_seed": int(args.seed),
        "repeat_seeds": repeat_seeds,
        "n_repeats": int(args.n_repeats),
        "cv_folds": int(args.cv_folds),
        "lam_grid": lam_grid,
        "l1_ratio_grid": l1_ratio_values,
        "scenarios": [asdict(s) for s in scenarios],
        "models": [asdict(m) for m in model_specs],
        "priors": [asdict(p) for p in prior_specs],
        "shard_index": int(args.shard_index),
        "shard_count": int(args.shard_count),
        "n_work_items": len(work_items),
    }
    return records, metadata


def summarize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    group_cols = [
        "scenario",
        "total_samples",
        "n_features",
        "n_active",
        "inactive_beta_mode",
        "prior_name",
        "rho",
        "model_name",
        "l1_ratio",
        "n_train",
        "n_test",
    ]
    summary = (
        df.groupby(group_cols, dropna=False)
        .agg(
            cindex_ipcw_mean=("cindex_ipcw", "mean"),
            cindex_ipcw_std=("cindex_ipcw", "std"),
            ibs_mean=("ibs", "mean"),
            ibs_std=("ibs", "std"),
            best_lambda_mean=("best_lambda", "mean"),
            best_lambda_std=("best_lambda", "std"),
            censoring_rate_mean=("censoring_rate", "mean"),
            n_runs=("repeat", "count"),
        )
        .reset_index()
    )
    return summary


def summarize_records(records: Sequence[ExperimentRecord]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame([asdict(r) for r in records])
    return summarize_dataframe(df)


def save_records_csv(records: Sequence[ExperimentRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in records])
    df.to_csv(output_path, index=False)


def save_summary_csv(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False, float_format="%.4f")


def method_label(row: pd.Series) -> str:
    prior_name = str(row["prior_name"])
    rho = str(row["rho"])
    model_name = str(row["model_name"])
    family = family_label(model_name)
    if model_name == "cox_adaptive_lasso":
        return "Adaptive Lasso CoxPH"
    if prior_name == "none":
        if model_name.startswith("cox"):
            base = "Elastic-Net CoxPH"
        elif model_name.startswith("survival_forest"):
            base = "Survival Forest"
        else:
            base = family
        return base
    if prior_name == "float_with_uncertainty":
        return f"LLM augmented {family}, $q$ = {rho}"
    return f"{family}, {prior_name}, $q$ = {rho}"


def family_label(model_name: str) -> str:
    if model_name.startswith("cox"):
        return "CoxPH"
    if model_name.startswith("survival_forest"):
        return "Survival Forest"
    return model_name


def family_display_order(family: str) -> int:
    order = {"CoxPH": 0, "Survival Forest": 1}
    return order.get(family, 99)


def build_plot_dataframe(summary: pd.DataFrame) -> pd.DataFrame:
    plot_df = summary.copy()
    plot_df["family"] = plot_df["model_name"].map(family_label)
    plot_df["method"] = plot_df.apply(method_label, axis=1)
    plot_df["family_order"] = plot_df["family"].map(family_display_order)
    plot_df["method_order"] = plot_df["model_name"].map(
        lambda name: 0
        if name in {"cox_lasso", "survival_forest"}
        else (1 if "adaptive_lasso" in name else 2)
    )
    plot_df["rho_order"] = plot_df["rho"].map(lambda x: 99.0 if str(x) == "na" else -float(x))
    return plot_df


def method_style(method: str) -> Tuple[str, str]:
    if method.startswith("Adaptive Lasso"):
        return "#31a354", "--"
    if method.startswith("LLM augmented"):
        num_matches = re.findall(r"([0-9]+\.[0-9]+)", method)
        rho = float(num_matches[-1]) if num_matches else 0.5
        if "Survival Forest" in method:
            if rho >= 0.999:
                base = "#99000d"
            elif rho >= 0.899:
                base = "#cb181d"
            elif rho >= 0.699:
                base = "#fb6a4a"
            else:
                base = "#fcbba1"
        else:
            if rho >= 0.999:
                base = "#08519c"
            elif rho >= 0.899:
                base = "#2171b5"
            elif rho >= 0.699:
                base = "#6baed6"
            else:
                base = "#bdd7e7"
        linestyle = "-"
        return base, linestyle
    if method == "Elastic-Net CoxPH":
        base = "#4d4d4d"
    elif method == "Survival Forest":
        base = "#8c510a"
    else:
        base = "#111111"
    linestyle = "--" if "lasso" in method.lower() else "-"
    return base, linestyle


def reference_model_name(model_name: str) -> str:
    if model_name in {"cox_lasso", "cox_weighted"}:
        return "cox_lasso"
    if model_name in {"survival_forest", "survival_forest_weighted"}:
        return "survival_forest"
    return model_name


def select_best_penalty_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty or "l1_ratio" not in summary.columns:
        return summary.copy()

    df = summary.copy()
    df["reference_model"] = df["model_name"].map(reference_model_name)
    selection_keys = [
        "reference_model",
        "scenario",
        "total_samples",
        "n_features",
        "n_active",
        "inactive_beta_mode",
        "n_train",
        "n_test",
    ]

    baseline_refs = df[df["model_name"] == df["reference_model"]].copy()
    if baseline_refs.empty:
        return df

    baseline_refs = baseline_refs.sort_values(
        selection_keys + ["cindex_ipcw_mean", "ibs_mean", "l1_ratio"],
        ascending=[True] * len(selection_keys) + [False, True, True],
    )
    best_refs = baseline_refs.groupby(selection_keys, dropna=False, as_index=False).head(1).copy()
    best_refs = best_refs[selection_keys + ["l1_ratio"]].rename(columns={"l1_ratio": "selected_l1_ratio"})

    merged = df.merge(best_refs, on=selection_keys, how="left")
    keep_mask = merged["selected_l1_ratio"].isna() | np.isclose(
        merged["l1_ratio"].to_numpy(dtype=float),
        merged["selected_l1_ratio"].to_numpy(dtype=float),
    )
    return merged.loc[keep_mask].drop(columns=["reference_model", "selected_l1_ratio"])


def save_summary_png_single(summary: pd.DataFrame, output_path: Path, family: str, inactive_mode: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No simulation results available.", ha="center", va="center")
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    plot_df = build_plot_dataframe(summary)
    plot_df = plot_df[plot_df["family"] == family].copy()
    plot_df = plot_df[plot_df["inactive_beta_mode"] == inactive_mode].copy()
    if plot_df.empty:
        return
    method_meta = (
        plot_df[["method", "method_order", "rho_order"]]
        .drop_duplicates()
        .sort_values(["method_order", "rho_order", "method"])
    )
    methods = method_meta["method"].tolist()
    panel_specs = [
        ("n_train", "cindex_ipcw_mean"),
        ("n_train", "ibs_mean"),
        ("n_features", "cindex_ipcw_mean"),
        ("n_features", "ibs_mean"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8), constrained_layout=False)
    axes = np.asarray([axes])

    legend_handles = {}

    mode_df = plot_df
    for col_idx, (x_col, y_col) in enumerate(panel_specs):
        ax = axes[0, col_idx]
        y_std_col = y_col.replace("_mean", "_std")
        grouped = mode_df.groupby([x_col, "method"], dropna=False)
        agg = grouped[y_col].mean().reset_index(name=y_col)
        if y_std_col in mode_df.columns and "n_runs" in mode_df.columns:
            ci = (
                grouped[[y_std_col, "n_runs"]]
                .mean()
                .reset_index()
            )
            ci["ci_half_width"] = 1.96 * ci[y_std_col] / np.sqrt(np.maximum(ci["n_runs"], 1.0))
            agg = agg.merge(ci[[x_col, "method", "ci_half_width"]], on=[x_col, "method"], how="left")
        else:
            agg["ci_half_width"] = np.nan
        agg = agg.sort_values([x_col, "method"])
        for method in methods:
            sub = agg[agg["method"] == method]
            if sub.empty:
                continue
            color, linestyle = method_style(method)
            x_vals = sub[x_col].to_numpy(dtype=float)
            y_vals = sub[y_col].to_numpy(dtype=float)
            ci_vals = sub["ci_half_width"].to_numpy(dtype=float)
            valid_ci = np.isfinite(ci_vals)
            if np.any(valid_ci):
                ax.fill_between(
                    x_vals[valid_ci],
                    (y_vals - ci_vals)[valid_ci],
                    (y_vals + ci_vals)[valid_ci],
                    color=color,
                    alpha=0.14,
                    linewidth=0.0,
                )
            (line,) = ax.plot(
                x_vals,
                y_vals,
                marker="o",
                linewidth=2.1 if ("lasso" in method or method == "baseline") else 1.8,
                markersize=4,
                color=color,
                linestyle=linestyle,
                label=method,
            )
            legend_handles.setdefault(method, line)
        if col_idx == 0:
            ax.set_ylabel("C-index", fontsize=13)
        elif col_idx == 1:
            ax.set_ylabel("Integrated Brier Score", fontsize=13)
        elif col_idx == 2:
            ax.set_ylabel("C-index", fontsize=13)
        else:
            ax.set_ylabel("Integrated Brier Score", fontsize=13)
        ax.set_xlabel(
            "Training Samples ($n_{train}$)" if x_col == "n_train" else "Number of Features ($p$)",
            fontsize=13,
        )
        if x_col == "n_train":
            x_ticks = sorted(mode_df["n_train"].dropna().astype(int).unique().tolist())
            if x_ticks:
                ax.set_xticks(x_ticks)
                ax.set_xlim(min(x_ticks), max(x_ticks))
        elif x_col == "n_features":
            x_ticks = sorted(mode_df["n_features"].dropna().astype(int).unique().tolist())
            if x_ticks:
                ax.set_xticks(x_ticks)
                ax.set_xlim(min(x_ticks), max(x_ticks))
        ax.tick_params(axis="both", labelsize=11)
        ax.grid(alpha=0.22, linewidth=0.6)

    fig.suptitle(
        "Effect of Knowledge Augmentation on Survival Models",
        y=0.98,
        fontsize=18,
    )
    fig.legend(
        [legend_handles[m] for m in methods if m in legend_handles],
        [m for m in methods if m in legend_handles],
        loc="center left",
        ncol=1,
        frameon=False,
        bbox_to_anchor=(0.84, 0.5),
    )
    fig.subplots_adjust(bottom=0.16, top=0.86, left=0.08, right=0.84, wspace=0.25)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_cox_baseline_cindex_png(summary: pd.DataFrame, output_path: Path) -> Optional[Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        return None

    summary = select_best_penalty_summary(summary)
    plot_df = summary.copy()
    plot_df = plot_df[plot_df["prior_name"] == "none"].copy()
    plot_df = plot_df[plot_df["model_name"].isin(["cox_lasso", "cox_adaptive_lasso"])].copy()
    if plot_df.empty:
        return None

    label_map = {
        "cox_lasso": "Elastic-Net CoxPH",
        "cox_adaptive_lasso": "Adaptive Lasso CoxPH",
    }
    color_map = {
        "cox_lasso": "#4d4d4d",
        "cox_adaptive_lasso": "#31a354",
    }
    linestyle_map = {
        "cox_lasso": "-",
        "cox_adaptive_lasso": "--",
    }
    mode_df = plot_df[plot_df["inactive_beta_mode"] == "sparse"].copy()
    if mode_df.empty:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=False)

    legend_handles: Dict[str, object] = {}

    panel_specs = [
        (
            axes[0],
            mode_df.copy(),
            "n_train",
            "Training Samples ($n_{train}$)",
            "",
        ),
        (
            axes[1],
            mode_df.copy(),
            "n_features",
            "Number of Features ($p$)",
            "",
        ),
    ]

    for ax, sub_df, x_col, x_label, title in panel_specs:
        grouped = sub_df.groupby([x_col, "model_name"], dropna=False)
        agg = grouped["cindex_ipcw_mean"].mean().reset_index(name="cindex_ipcw_mean")
        ci = grouped[["cindex_ipcw_std", "n_runs"]].mean().reset_index()
        ci["ci_half_width"] = 1.96 * ci["cindex_ipcw_std"] / np.sqrt(np.maximum(ci["n_runs"], 1.0))
        agg = agg.merge(ci[[x_col, "model_name", "ci_half_width"]], on=[x_col, "model_name"], how="left")

        for model_name in ["cox_lasso", "cox_adaptive_lasso"]:
            sub = agg[agg["model_name"] == model_name].sort_values(x_col)
            if sub.empty:
                continue
            x_vals = sub[x_col].to_numpy(dtype=float)
            y_vals = sub["cindex_ipcw_mean"].to_numpy(dtype=float)
            ci_vals = sub["ci_half_width"].to_numpy(dtype=float)
            color = color_map[model_name]
            linestyle = linestyle_map[model_name]
            label = label_map[model_name]

            valid_ci = np.isfinite(ci_vals)
            if np.any(valid_ci):
                ax.fill_between(
                    x_vals[valid_ci],
                    (y_vals - ci_vals)[valid_ci],
                    (y_vals + ci_vals)[valid_ci],
                    color=color,
                    alpha=0.12,
                    linewidth=0.0,
                )
            (line,) = ax.plot(
                x_vals,
                y_vals,
                marker="o",
                linewidth=2.2,
                markersize=4.5,
                color=color,
                linestyle=linestyle,
                label=label,
            )
            legend_handles.setdefault(label, line)

        ax.set_ylabel("C-index", fontsize=18)
        ax.set_xlabel(x_label, fontsize=18)
        ax.tick_params(axis="both", labelsize=16)
        ax.grid(alpha=0.22, linewidth=0.6)
        x_ticks = sorted(sub_df[x_col].dropna().astype(int).unique().tolist())
        if x_ticks:
            ax.set_xticks(x_ticks)
            ax.set_xlim(min(x_ticks), max(x_ticks))
        if title:
            ax.set_title(title, fontsize=17)

    fig.legend(
        [legend_handles[k] for k in ["Elastic-Net CoxPH", "Adaptive Lasso CoxPH"] if k in legend_handles],
        [k for k in ["Elastic-Net CoxPH", "Adaptive Lasso CoxPH"] if k in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
        fontsize=17,
    )
    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.09, right=0.98, wspace=0.26)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_summary_png(summary: pd.DataFrame, output_path: Path) -> List[Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        save_summary_png_single(summary, output_path, "No family", "No mode")
        return [output_path]

    summary = select_best_penalty_summary(summary)
    saved_paths: List[Path] = []
    stem = output_path.stem
    suffix = output_path.suffix or ".png"
    parent = output_path.parent

    family_df = summary[["model_name"]].drop_duplicates().copy()
    family_df["family"] = family_df["model_name"].map(family_label)
    families = (
        family_df["family"]
        .drop_duplicates()
        .tolist()
    )
    for family in sorted(families, key=family_display_order):
        family_subset = summary[summary["model_name"].map(family_label) == family].copy()
        for inactive_mode in ["sparse", "noisy"]:
            subset = family_subset[family_subset["inactive_beta_mode"] == inactive_mode].copy()
            if subset.empty:
                continue
            family_slug = family.lower().replace(" ", "_")
            setting_path = parent / f"{stem}_{family_slug}_{inactive_mode}_elastic_net_best{suffix}"
            save_summary_png_single(subset, setting_path, family, inactive_mode)
            saved_paths.append(setting_path)
    baseline_cindex_path = parent / f"{stem}_coxph_baselines_cindex{suffix}"
    saved_baseline = save_cox_baseline_cindex_png(summary, baseline_cindex_path)
    if saved_baseline is not None:
        saved_paths.append(saved_baseline)
    return saved_paths


def save_data_overview_png(args: argparse.Namespace, output_path: Path) -> Path:
    from lifelines import KaplanMeierFitter

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scenarios = build_scenarios(args)
    if not scenarios:
        raise ValueError("No valid scenario available for the data overview figure.")

    # Use the first configured scenario as the representative synthetic design.
    scenario = scenarios[0]
    rng = np.random.default_rng(args.seed)
    (
        x,
        observed_time,
        event,
        beta_true,
        support,
        ground_truth_score,
        event_time,
        censor_time,
    ) = generate_survival_components(rng, scenario, args.baseline_hazard, args.censoring_hazard)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.22)

    ax_time = fig.add_subplot(gs[0, 0])
    event_mask = event.astype(bool)
    ax_time.hist(
        observed_time[event_mask],
        bins=28,
        alpha=0.75,
        color="#2166ac",
        label="Observed events",
    )
    ax_time.hist(
        observed_time[~event_mask],
        bins=28,
        alpha=0.65,
        color="#ef8a62",
        label="Observed censoring",
    )
    ax_time.set_title("Observed Follow-Up Time")
    ax_time.set_xlabel("Observed time")
    ax_time.set_ylabel("Count")
    ax_time.grid(alpha=0.18)
    ax_time.legend(frameon=False)

    ax_censor = fig.add_subplot(gs[0, 1])
    kmf = KaplanMeierFitter()
    kmf.fit(observed_time, event_observed=event.astype(bool), label="KM survival estimate")
    kmf.plot_survival_function(ax=ax_censor, color="#4daf4a", linewidth=2.2, ci_show=True)
    censoring_rate = 1.0 - float(np.mean(event.astype(float)))
    event_rate = float(np.mean(event.astype(float)))
    median_time = float(np.median(observed_time))
    ax_censor.axvline(median_time, color="#636363", linestyle="--", linewidth=1.4)
    ax_censor.text(
        0.98,
        0.95,
        f"event rate = {event_rate:.2f}\ncensoring rate = {censoring_rate:.2f}\nmedian observed time = {median_time:.2f}",
        transform=ax_censor.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8),
    )
    ax_censor.set_title("Kaplan-Meier Survival Curve")
    ax_censor.set_xlabel("Time")
    ax_censor.set_ylabel("Survival probability")
    ax_censor.set_ylim(0.0, 1.02)
    ax_censor.grid(alpha=0.18)
    ax_censor.legend(frameon=False)

    ax_support = fig.add_subplot(gs[1, 0])
    feature_idx = np.arange(1, scenario.n_features + 1)
    colors = np.where(np.isin(np.arange(scenario.n_features), support), "#d73027", "#bdbdbd")
    ax_support.bar(feature_idx, ground_truth_score, color=colors, width=0.9)
    ax_support.set_title("Full Feature Space and True Support")
    ax_support.set_xlabel("Feature index")
    ax_support.set_ylabel("Ground-truth score")
    ax_support.grid(alpha=0.18, axis="y")
    ax_support.set_xlim(0.5, scenario.n_features + 0.5)
    active_start = int(support[0] + 1)
    active_end = int(support[-1] + 1)
    ax_support.axvspan(active_start - 0.5, active_end + 0.5, color="#fee090", alpha=0.25)
    ax_support.text(
        0.02,
        0.95,
        f"active block = features {active_start}-{active_end}",
        transform=ax_support.transAxes,
        ha="left",
        va="top",
        fontsize=10,
    )

    ax_active = fig.add_subplot(gs[1, 1])
    active_idx = support
    active_labels = [f"x{j + 1}" for j in active_idx]
    active_beta = beta_true[active_idx]
    active_colors = ["#1f78b4" if val > 0 else "#e31a1c" for val in active_beta]
    ax_active.bar(active_labels, active_beta, color=active_colors)
    ax_active.axhline(0.0, color="#333333", linewidth=1.0)
    ax_active.set_title("Active Set Coefficients")
    ax_active.set_xlabel("Active feature")
    ax_active.set_ylabel("Coefficient value")
    ax_active.grid(alpha=0.18, axis="y")
    ax_active.tick_params(axis="x", rotation=35)
    for idx, val in enumerate(active_beta):
        va = "bottom" if val >= 0 else "top"
        offset = 0.02 if val >= 0 else -0.02
        ax_active.text(idx, val + offset, f"{val:.2f}", ha="center", va=va, fontsize=9)

    fig.suptitle(
        "Synthetic Data Overview\n"
        f"N={scenario.total_samples}, p={scenario.n_features}, active set={scenario.n_active}, "
        f"train n={scenario.train_size}, inactive={scenario.inactive_beta_mode}, "
        f"baseline hazard={args.baseline_hazard:g}, censoring hazard={args.censoring_hazard:g}",
        y=0.98,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_metadata(metadata: Dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2) + "\n")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Expanded oracle simulation for knowledge-guided survival models")
    p.add_argument("--n-grid", type=str, default="100,200,300,500")
    p.add_argument("--total-samples", type=int, default=1000)
    p.add_argument("--p-grid", type=str, default="70")
    p.add_argument("--s-grid", type=str, default="11")
    p.add_argument(
        "--models",
        type=str,
        default="cox_lasso,cox_adaptive_lasso,cox_weighted,survival_forest,survival_forest_weighted",
    )
    p.add_argument("--rho-list", type=str, default="1.0,0.9,0.7,0.5")
    p.add_argument(
        "--inactive-beta-modes",
        type=str,
        default="sparse",
        help="Comma-separated inactive coefficient regimes: sparse (all zeros) and/or noisy (Unif(-0.01,0.01)).",
    )
    p.add_argument("--l1-ratio-grid", type=str, default="0.0,0.5,1.0")
    p.add_argument("--lam-grid", type=str, default="0.001,0.01,0.1,0.5,1,5")    
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--baseline-hazard", type=float, default=0.001)
    p.add_argument("--censoring-hazard", type=float, default=0.002)
    p.add_argument("--noise-kind", type=str, default="uniform", choices=["uniform", "normal"])
    p.add_argument("--ibs-num-times", type=int, default=15)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--raw-only", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--data-overview-only", action="store_true")
    p.add_argument("--skip-overview", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--output-summary-csv", type=str, default="results/simulation_summary.csv")
    p.add_argument("--output-summary-png", type=str, default="results/simulation_summary.png")
    p.add_argument("--output-data-overview-png", type=str, default="results/simulation_data_overview.png")
    p.add_argument("--output-raw-csv", type=str, default="results/simulation_raw.csv")
    p.add_argument("--output-metadata", type=str, default="results/simulation_metadata.json")
    return p


def resolve_simulation_output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path]:
    default_raw = "results/simulation_raw.csv"
    default_summary = "results/simulation_summary.csv"
    default_png = "results/simulation_summary.png"
    default_overview = "results/simulation_data_overview.png"
    default_meta = "results/simulation_metadata.json"

    use_timestamp_dir = (
        (not args.summary_only)
        and (not args.plot_only)
        and (not args.data_overview_only)
        and args.output_raw_csv == default_raw
        and args.output_summary_csv == default_summary
        and args.output_summary_png == default_png
        and args.output_data_overview_png == default_overview
        and args.output_metadata == default_meta
    )

    if use_timestamp_dir:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("results") / f"simulation_run_{stamp}"
        return (
            (run_dir / "simulation_raw.csv").expanduser().resolve(),
            (run_dir / "simulation_summary.csv").expanduser().resolve(),
            (run_dir / "simulation_summary.png").expanduser().resolve(),
            (run_dir / "simulation_data_overview.png").expanduser().resolve(),
            (run_dir / "simulation_metadata.json").expanduser().resolve(),
        )

    return (
        Path(args.output_raw_csv).expanduser().resolve(),
        Path(args.output_summary_csv).expanduser().resolve(),
        Path(args.output_summary_png).expanduser().resolve(),
        Path(args.output_data_overview_png).expanduser().resolve(),
        Path(args.output_metadata).expanduser().resolve(),
    )


def main() -> None:
    args = build_argparser().parse_args()
    raw_path, summary_path, png_path, overview_png_path, metadata_path = resolve_simulation_output_paths(args)

    print("Output paths:")
    print(f"  raw: {raw_path}")
    print(f"  summary: {summary_path}")
    print(f"  summary_png: {png_path}")
    print(f"  data_overview_png: {overview_png_path}")
    print(f"  metadata: {metadata_path}")
    print(f"  run_dir: {raw_path.parent}")

    if args.summary_only:
        if not raw_path.exists():
            raise FileNotFoundError("No existing raw CSV found for --summary-only.")
        summary = summarize_dataframe(pd.read_csv(raw_path))
        save_summary_csv(summary, summary_path)
        print(f"Saved summary to: {summary_path}")
        return

    if args.plot_only:
        if summary_path.exists():
            summary = pd.read_csv(summary_path)
        elif raw_path.exists():
            summary = summarize_dataframe(pd.read_csv(raw_path))
            save_summary_csv(summary, summary_path)
        else:
            raise FileNotFoundError("No existing summary or raw CSV found for --plot-only.")
        saved_pngs = save_summary_png(summary, png_path)
        print("Saved summary figures:")
        for path in saved_pngs:
            print(path)
        return

    if args.data_overview_only:
        saved_path = save_data_overview_png(args, overview_png_path)
        print(f"Saved data overview figure to: {saved_path}")
        return

    overview_saved_path: Optional[Path] = None
    if not args.skip_overview:
        overview_saved_path = save_data_overview_png(args, overview_png_path)
        print(f"Saved data overview figure to: {overview_saved_path}")

    if raw_path.exists():
        raw_path.unlink()
    initialize_raw_csv(raw_path)

    records, metadata = run_experiment(args, raw_output_path=raw_path)
    if args.raw_only:
        save_metadata(metadata, metadata_path)
        print(f"Saved raw results to: {raw_path}")
        print(f"Saved metadata to: {metadata_path}")
        return
    if raw_path.exists() and raw_path.stat().st_size > 0:
        raw_df = pd.read_csv(raw_path)
        summary = summarize_dataframe(raw_df)
    else:
        summary = summarize_records(records)
        save_records_csv(records, raw_path)
    save_summary_csv(summary, summary_path)
    saved_pngs = save_summary_png(summary, png_path)
    save_metadata(metadata, metadata_path)
    print(f"Saved raw results to: {raw_path}")
    print(f"Saved summary to: {summary_path}")
    print("Saved summary figures:")
    for path in saved_pngs:
        print(path)
    if overview_saved_path is not None:
        print(f"Saved data overview figure to: {overview_saved_path}")
    print(f"Saved metadata to: {metadata_path}")


if __name__ == "__main__":
    main()
