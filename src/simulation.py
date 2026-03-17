#!/usr/bin/env python3
"""Scenario-based oracle simulation for knowledge-guided survival modeling.

This benchmark expands the original oracle experiment in four directions:
1) Multiple dimensional regimes via grids over training n and p.
2) Multiple covariate generation mechanisms.
3) Multiple prior encodings, including noisy float scores and rank-based priors.
4) Multiple model families: Cox PH and Weibull AFT, each with
   baseline and knowledge-guided variants where applicable.

Survival times are generated from a Cox proportional hazards model with a
constant baseline hazard.

How to run:
1) Rebuild summary CSV only:      python src/simulation.py --summary-only
2) Rebuild summary figures only:  python src/simulation.py --plot-only
3) Run full experiment with progress bar:  python src/simulation.py (need to refactor so that i can use hpc)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from augment import (
    adapt_weights_with_conflict,
    build_prior_specs,
    generate_prior_values,
    prior_to_penalty_weights,
)
from coxph import fit_coxph_model
from sim_types import Dataset, ExperimentRecord, ModelSpec, PriorSpec, RAW_FIELDNAMES, Scenario
from weibullaft import fit_weibullaft_model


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


def append_record_csv(record: ExperimentRecord, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = (not output_path.exists()) or output_path.stat().st_size == 0
    with output_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDNAMES)
        if needs_header:
            writer.writeheader()
        writer.writerow(asdict(record))


def parse_int_list(value: str) -> List[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def parse_float_list(value: str) -> List[float]:
    return [float(v.strip()) for v in value.split(",") if v.strip()]


def parse_name_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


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


def generate_aft_past_design(
    rng: np.random.Generator,
    scenario: Scenario,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Generalized version of the pasted AFT construction:
    # the final 11 columns are always the active block, with 5 categorical
    # variables followed by 6 numerical variables, and the two columns
    # immediately before them play the quadratic and cubic nuisance roles.
    n_total = scenario.total_samples
    p = scenario.n_features
    if p < 13:
        raise ValueError("This AFT construction requires n_features >= 13.")

    cat_start = p - 11
    num_start = p - 6
    quad_idx = p - 13
    cubic_idx = p - 12

    x = np.zeros((n_total, p), dtype=float)

    normal_idx = list(range(0, cat_start))
    normal_idx.extend(range(num_start, p))
    normal_scales = np.ones(p, dtype=float)
    normal_scales[quad_idx] = math.sqrt(2.0)
    normal_scales[cubic_idx] = math.sqrt(15.0)
    normal_scales[num_start + 1] = math.sqrt(2.0)
    normal_scales[num_start + 2] = math.sqrt(15.0)
    normal_scales[num_start + 4] = math.sqrt(2.0)
    normal_scales[num_start + 5] = math.sqrt(15.0)
    for idx in normal_idx:
        x[:, idx] = rng.normal(loc=0.0, scale=normal_scales[idx], size=n_total)

    # Five 3-level categorical covariates occupying the final active block.
    for offset in range(5):
        idx = cat_start + offset
        raw_j = 490 + offset
        p1 = 0.2
        p2 = 0.7 - (494 - raw_j) / 10.0
        p3 = 1.0 - p1 - p2
        x[:, idx] = rng.choice(np.array([1.0, 2.0, 3.0]), size=n_total, p=[p1, p2, p3])

    beta_small = rng.uniform(-0.05, 0.05, size=cat_start)
    beta = np.zeros(p, dtype=float)
    beta[:cat_start] = beta_small

    # The two nuisance nonlinear terms immediately preceding the active block
    # remain in the same small-noise regime as the linear nuisance effects.
    eta = np.zeros(n_total, dtype=float)
    eta += x[:, :quad_idx] @ beta[:quad_idx]
    eta += beta[quad_idx] * np.square(x[:, quad_idx])
    eta += beta[cubic_idx] * np.power(x[:, cubic_idx], 3.0)

    categorical_effects = [
        (-0.30, 0.30),
        (-0.50, 1.00),
        (-1.00, 1.00),
        (1.00, 1.00),
        (1.00, 1.50),
    ]
    # Important predictors are exactly the final 11 columns:
    #   - the first 5 within that block are categorical actives
    #   - the final 6 within that block are numerical actives
    #
    # Significant categorical effects for the last 11-feature block:
    # These are moderated from the original very-large effects so the
    # benchmark remains challenging without inducing frequent quasi-separation,
    # which otherwise makes the comparison between lasso and knowledge-guided
    # penalties unfairly dominated by numerical pathologies.
    # cat 1: I(level=2) -> -0.30, I(level=3) -> 0.30
    # cat 2: I(level=2) -> -0.50, I(level=3) -> 1.00
    # cat 3: I(level=2) -> -1.00, I(level=3) -> 1.00
    # cat 4: I(level=2) -> 1.00,  I(level=3) -> 1.00
    # cat 5: I(level=2) -> 1.00,  I(level=3) -> 1.50
    for offset, (beta_lvl2, beta_lvl3) in enumerate(categorical_effects):
        idx = cat_start + offset
        eta += beta_lvl2 * (x[:, idx] == 2.0).astype(float)
        eta += beta_lvl3 * (x[:, idx] == 3.0).astype(float)

    powers = np.array([1.0, 2.0, 3.0], dtype=float)
    # Significant numerical effects for the last 6 columns:
    # num 1: beta * sd =  0.6  -> beta ~=  0.6
    # num 2: beta * sd =  0.7  -> beta ~=  0.7 / sqrt(2)  ~=  0.495
    # num 3: beta * sd =  0.8  -> beta ~=  0.8 / sqrt(15) ~=  0.207
    # num 4: beta * sd = -0.6  -> beta ~= -0.6
    # num 5: beta * sd = -0.7  -> beta ~= -0.7 / sqrt(2)  ~= -0.495
    # num 6: beta * sd = -0.8  -> beta ~= -0.8 / sqrt(15) ~= -0.207
    for k_idx, power in enumerate(powers, start=1):
        left_idx = num_start + k_idx - 1
        right_idx = num_start + 3 + k_idx - 1
        left_coef = (0.5 + k_idx / 10.0) / float(np.std(x[:, left_idx], ddof=0))
        right_coef = -(0.5 + k_idx / 10.0) / float(np.std(x[:, right_idx], ddof=0))
        beta[left_idx] = left_coef
        beta[right_idx] = right_coef
        eta += left_coef * np.power(x[:, left_idx], power)
        eta += right_coef * np.power(x[:, right_idx], power)

    support = np.arange(cat_start, p, dtype=int)
    ground_truth_score = np.zeros(p, dtype=float)

    categorical_strength = np.asarray([max(abs(a), abs(b)) for a, b in categorical_effects], dtype=float)
    numerical_strength = np.asarray([abs(beta[idx]) for idx in range(num_start, p)], dtype=float)
    active_strength = np.concatenate([categorical_strength, numerical_strength])
    active_strength = active_strength / max(float(np.max(active_strength)), 1e-12)
    ground_truth_score[support] = active_strength
    return x, eta, support, ground_truth_score


def generate_survival_dataset(
    rng: np.random.Generator,
    scenario: Scenario,
    baseline_hazard: float,
    censoring_hazard: float,
) -> Dataset:
    x, linear_predictor, support, ground_truth_score = generate_aft_past_design(rng, scenario)
    beta_true = np.zeros(scenario.n_features, dtype=float)
    beta_true[support] = 1.0
    clipped_eta = np.clip(linear_predictor, -20.0, 20.0)
    uniforms = rng.uniform(0.0, 1.0, size=scenario.total_samples)
    event_time = -np.log(np.maximum(uniforms, 1e-12)) / (baseline_hazard * np.exp(clipped_eta))
    censor_time = rng.exponential(scale=1.0 / censoring_hazard, size=scenario.total_samples)
    observed_time = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(bool)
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
        "cox_weighted": ModelSpec(name="cox_weighted", family="cox", weighted=True),
        "cox_kasurv": ModelSpec(name="cox_kasurv", family="cox", weighted=True, conflict_adaptive=True),
        "weibull_aft": ModelSpec(name="weibull_aft", family="aft", weighted=False),
        "weibull_aft_weighted": ModelSpec(name="weibull_aft_weighted", family="aft", weighted=True),
        "weibull_aft_kasurv": ModelSpec(name="weibull_aft_kasurv", family="aft", weighted=True, conflict_adaptive=True),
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
    penalty_weights: np.ndarray,
    feature_names: Sequence[str],
    args: argparse.Namespace,
):
    if spec.family == "cox":
        return fit_coxph_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=lam,
            penalty_weights=penalty_weights,
            feature_names=list(feature_names),
            weighted=spec.weighted,
        )
    if spec.family == "aft":
        return fit_weibullaft_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=lam,
            penalty_weights=penalty_weights,
            feature_names=list(feature_names),
            weighted=spec.weighted,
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

    y_train = make_structured_survival(time_train, event_train)
    y_test = make_structured_survival(time_test, event_test)
    risk_test = fitted.predict_risk(x_test)
    tau = censoring_safe_tau(time_train, event_train, time_test)

    cindex = float("nan")
    if tau is not None:
        cindex = float(concordance_index_ipcw(y_train, y_test, risk_test, tau=tau)[0])

    ibs = float("nan")
    ibs_times = np.asarray(time_grid, dtype=float)
    if tau is not None:
        ibs_times = ibs_times[ibs_times < tau]
    if ibs_times.size > 0:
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
    penalty_weights: np.ndarray,
    feature_names: Sequence[str],
    lam_grid: Sequence[float],
    n_folds: int,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> float:
    folds = kfold_indices(x_train.shape[0], n_folds, rng)
    best_lambda = float(lam_grid[0])
    best_score = -np.inf

    for lam in lam_grid:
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
                fitted = fit_model(spec, x_tr, t_tr, e_tr, float(lam), penalty_weights, feature_names, args)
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

    return best_lambda


def build_scenarios(args: argparse.Namespace) -> List[Scenario]:
    train_grid = parse_int_list(args.n_grid)
    p_grid = parse_int_list(args.p_grid)
    s_grid = parse_int_list(args.s_grid)
    expected_active = 11
    if any(s != expected_active for s in s_grid):
        raise ValueError(
            f"s-grid must equal the fixed active set size {expected_active}."
        )
    scenarios: List[Scenario] = []
    for n_train in train_grid:
        for p in p_grid:
            if p < 13:
                raise ValueError("This Cox PH simulation setup requires p >= 13.")
            if n_train >= args.total_samples:
                continue
            name = f"ntrain{n_train}_N{args.total_samples}_p{p}_s{expected_active}_past_aft"
            scenarios.append(
                Scenario(
                    name=name,
                    total_samples=int(args.total_samples),
                    train_size=int(n_train),
                    n_features=p,
                    n_active=expected_active,
                    covariate_kind="past_aft",
                )
            )
    return scenarios

def run_experiment(args: argparse.Namespace, raw_output_path: Optional[Path] = None) -> Tuple[List[ExperimentRecord], Dict[str, object]]:
    model_specs = build_model_specs(parse_name_list(args.models))

    scenarios = build_scenarios(args)
    prior_specs = build_prior_specs()
    rho_values = parse_float_list(args.rho_list)
    lam_grid = sorted(set(parse_float_list(args.lam_grid)))
    rng_master = np.random.default_rng(args.seed)

    weighted_models = [m for m in model_specs if m.weighted]
    baseline_models = [m for m in model_specs if not m.weighted]
    baseline_prior = PriorSpec(name="none", uses_uncertainty=False, kind="float_score")

    total_runs = args.n_repeats * len(scenarios) * (
        len(baseline_models) + len(weighted_models) * (2 * len(rho_values) + 1)
    )
    progress = ProgressTracker(total_runs, enabled=(not args.no_progress))

    records: List[ExperimentRecord] = []
    repeat_seeds = [int(x) for x in rng_master.integers(0, 2**32 - 1, size=args.n_repeats)]

    try:
        for rep_idx, rep_seed in enumerate(repeat_seeds):
            rng_rep = np.random.default_rng(rep_seed)
            for scenario in scenarios:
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
                baseline_importance_by_family: Dict[str, np.ndarray] = {}

                # Baseline models are evaluated once per scenario/repeat.
                for spec in baseline_models:
                    penalty_weights = np.ones(scenario.n_features, dtype=float)
                    best_lambda = tune_lambda(
                        spec,
                        x_train,
                        t_train,
                        e_train,
                        penalty_weights,
                        feature_names,
                        lam_grid,
                        args.cv_folds,
                        np.random.default_rng(rng_rep.integers(0, 2**32 - 1)),
                        args,
                    )
                    try:
                        fitted = fit_model(spec, x_train, t_train, e_train, best_lambda, penalty_weights, feature_names, args)
                        baseline_importance_by_family[spec.family] = fitted.feature_importance()
                        cindex, ibs = evaluate_model(fitted, x_train, t_train, e_train, x_test, t_test, e_test, time_grid)
                        record = ExperimentRecord(
                                seed=args.seed,
                                repeat=rep_idx,
                                scenario=scenario.name,
                                total_samples=scenario.total_samples,
                                n_features=scenario.n_features,
                                n_active=scenario.n_active,
                                covariate_kind=scenario.covariate_kind,
                                prior_name=baseline_prior.name,
                                rho="na",
                                model_name=spec.name,
                                best_lambda=best_lambda,
                                cindex_ipcw=cindex,
                                ibs=ibs,
                                n_train=n_train,
                                n_test=scenario.total_samples - n_train,
                                censoring_rate=censoring_rate,
                        )
                        records.append(record)
                        if raw_output_path is not None:
                            append_record_csv(record, raw_output_path)
                    except Exception:
                        pass
                    progress.update()

                # Knowledge-guided models vary over prior encodings.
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
                            if spec.conflict_adaptive:
                                data_importance = baseline_importance_by_family.get(spec.family)
                                if data_importance is not None:
                                    penalty_weights = adapt_weights_with_conflict(
                                        penalty_weights,
                                        prior_values,
                                        prior_spec,
                                        data_importance,
                                    )
                                else:
                                    penalty_weights = np.ones_like(penalty_weights, dtype=float)
                            best_lambda = tune_lambda(
                                spec,
                                x_train,
                                t_train,
                                e_train,
                                penalty_weights,
                                feature_names,
                                lam_grid,
                                args.cv_folds,
                                np.random.default_rng(rng_rep.integers(0, 2**32 - 1)),
                                args,
                            )
                            try:
                                fitted = fit_model(
                                    spec,
                                    x_train,
                                    t_train,
                                    e_train,
                                    best_lambda,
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
                                record = ExperimentRecord(
                                        seed=args.seed,
                                        repeat=rep_idx,
                                        scenario=scenario.name,
                                        total_samples=scenario.total_samples,
                                        n_features=scenario.n_features,
                                        n_active=scenario.n_active,
                                        covariate_kind=scenario.covariate_kind,
                                        prior_name=prior_spec.name,
                                        rho="na" if rho is None else f"{rho_value:.2f}",
                                        model_name=spec.name,
                                        best_lambda=best_lambda,
                                        cindex_ipcw=cindex,
                                        ibs=ibs,
                                        n_train=n_train,
                                        n_test=scenario.total_samples - n_train,
                                        censoring_rate=censoring_rate,
                                )
                                records.append(record)
                                if raw_output_path is not None:
                                    append_record_csv(record, raw_output_path)
                            except Exception:
                                pass
                            progress.update()
    finally:
        progress.close()

    metadata = {
        "master_seed": int(args.seed),
        "repeat_seeds": repeat_seeds,
        "n_repeats": int(args.n_repeats),
        "cv_folds": int(args.cv_folds),
        "lam_grid": lam_grid,
        "scenarios": [asdict(s) for s in scenarios],
        "models": [asdict(m) for m in model_specs],
        "priors": [asdict(p) for p in prior_specs],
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
        "covariate_kind",
        "prior_name",
        "rho",
        "model_name",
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
    if prior_name == "none":
        return "lasso"
    prefix = "kasurv, " if "kasurv" in model_name else ""
    if prior_name == "float_with_uncertainty":
        return f"{prefix}score, rho={rho}"
    if prior_name == "rank_with_uncertainty":
        return f"{prefix}rank, rho={rho}"
    if prior_name == "rank_without_uncertainty":
        return f"{prefix}rank, deterministic"
    return f"{prefix}{prior_name}, rho={rho}"


def family_label(model_name: str) -> str:
    if model_name.startswith("cox"):
        return "Cox"
    if model_name.startswith("weibull_aft"):
        return "Weibull AFT"
    return model_name


def family_order_key(model_name: str) -> int:
    if model_name.startswith("cox"):
        return 0
    if model_name.startswith("weibull_aft"):
        return 1
    return 99


def family_display_order(family: str) -> int:
    order = {"Cox": 0, "Weibull AFT": 1}
    return order.get(family, 99)


def build_plot_dataframe(summary: pd.DataFrame) -> pd.DataFrame:
    plot_df = summary.copy()
    plot_df["family"] = plot_df["model_name"].map(family_label)
    plot_df["method"] = plot_df.apply(method_label, axis=1)
    return plot_df


def save_summary_png_single(summary: pd.DataFrame, output_path: Path, title_suffix: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No simulation results available.", ha="center", va="center")
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    plot_df = build_plot_dataframe(summary)
    families = sorted(plot_df["family"].unique().tolist(), key=family_display_order)
    method_order = [
        "lasso",
        "score, rho=1.00",
        "score, rho=0.90",
        "score, rho=0.70",
        "score, rho=0.50",
        "rank, rho=1.00",
        "rank, rho=0.90",
        "rank, rho=0.70",
        "rank, rho=0.50",
        "kasurv, score, rho=1.00",
        "kasurv, score, rho=0.90",
        "kasurv, score, rho=0.70",
        "kasurv, score, rho=0.50",
        "kasurv, rank, rho=1.00",
        "kasurv, rank, rho=0.90",
        "kasurv, rank, rho=0.70",
        "kasurv, rank, rho=0.50",
    ]
    methods = [m for m in method_order if m in plot_df["method"].unique()]
    color_map = {
        "lasso": "#2f2f2f",
        "score, rho=1.00": "#084594",
        "score, rho=0.90": "#2171b5",
        "score, rho=0.70": "#6baed6",
        "score, rho=0.50": "#bdd7e7",
        "rank, rho=1.00": "#99000d",
        "rank, rho=0.90": "#cb181d",
        "rank, rho=0.70": "#fb6a4a",
        "rank, rho=0.50": "#fcae91",
        "kasurv, score, rho=1.00": "#005a32",
        "kasurv, score, rho=0.90": "#238b45",
        "kasurv, score, rho=0.70": "#41ab5d",
        "kasurv, score, rho=0.50": "#74c476",
        "kasurv, rank, rho=1.00": "#54278f",
        "kasurv, rank, rho=0.90": "#756bb1",
        "kasurv, rank, rho=0.70": "#9e9ac8",
        "kasurv, rank, rho=0.50": "#cbc9e2",
    }
    style_map = {m: ("--" if m == "lasso" else "-") for m in methods}

    panel_specs = [
        ("n_train", "cindex_ipcw_mean", "IPCW C-index vs training n"),
        ("n_train", "ibs_mean", "IBS vs training n"),
        ("n_features", "cindex_ipcw_mean", "IPCW C-index vs p"),
        ("n_features", "ibs_mean", "IBS vs p"),
    ]

    fig, axes = plt.subplots(len(families), 4, figsize=(22, 4.2 * len(families)), constrained_layout=False)
    if len(families) == 1:
        axes = np.asarray([axes])

    legend_handles = {}

    for row_idx, family in enumerate(families):
        family_df = plot_df[plot_df["family"] == family]
        for col_idx, (x_col, y_col, title) in enumerate(panel_specs):
            ax = axes[row_idx, col_idx]
            agg = (
                family_df.groupby([x_col, "method"], dropna=False)[y_col]
                .mean()
                .reset_index()
                .sort_values([x_col, "method"])
            )
            for method in methods:
                sub = agg[agg["method"] == method]
                if sub.empty:
                    continue
                (line,) = ax.plot(
                    sub[x_col].to_numpy(),
                    sub[y_col].to_numpy(),
                    marker="o",
                    linewidth=2.1 if method == "lasso" else 1.8,
                    markersize=4,
                    color=color_map.get(method, "#555555"),
                    linestyle=style_map.get(method, "-"),
                    label=method,
                )
                legend_handles.setdefault(method, line)
            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel(f"{family}\nIPCW C-index")
            elif col_idx == 1:
                ax.set_ylabel("IBS")
            elif col_idx == 2:
                ax.set_ylabel("IPCW C-index")
            else:
                ax.set_ylabel("IBS")
            ax.set_xlabel("training n" if x_col == "n_train" else "p")
            ax.grid(alpha=0.22, linewidth=0.6)

    total_vals = sorted(plot_df["total_samples"].unique().tolist()) if "total_samples" in plot_df.columns else []
    total_text = f", total N={total_vals[0]}" if len(total_vals) == 1 else ""
    fig.suptitle(
        f"Simulation Summary by Model Family\n{title_suffix}{total_text}",
        y=0.98,
    )
    fig.legend(
        [legend_handles[m] for m in methods if m in legend_handles],
        [m for m in methods if m in legend_handles],
        loc="lower center",
        ncol=min(4, max(1, len(methods))),
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.subplots_adjust(bottom=0.12, top=0.92, wspace=0.25, hspace=0.38)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary_png(summary: pd.DataFrame, output_path: Path) -> List[Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        save_summary_png_single(summary, output_path, "No settings available")
        return [output_path]

    saved_paths: List[Path] = []
    stem = output_path.stem
    suffix = output_path.suffix or ".png"
    parent = output_path.parent

    setting_df = summary[["n_active", "covariate_kind"]].drop_duplicates().sort_values(["n_active", "covariate_kind"])
    for row in setting_df.itertuples(index=False):
        n_active = int(row.n_active)
        cov_kind = str(row.covariate_kind)
        subset = summary[(summary["n_active"] == n_active) & (summary["covariate_kind"] == cov_kind)].copy()
        if subset.empty:
            continue
        setting_path = parent / f"{stem}_s{n_active}_{cov_kind}{suffix}"
        title_suffix = f"Setting: s={n_active}, covariance={cov_kind}"
        save_summary_png_single(subset, setting_path, title_suffix)
        saved_paths.append(setting_path)
    return saved_paths


def save_metadata(metadata: Dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2) + "\n")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Expanded oracle simulation for knowledge-guided survival models")
    p.add_argument("--n-grid", type=str, default="100,200,300,500")
    p.add_argument("--total-samples", type=int, default=1000)
    p.add_argument("--p-grid", type=str, default="80")
    p.add_argument("--s-grid", type=str, default="11")
    p.add_argument(
        "--models",
        type=str,
        default="cox_lasso,cox_weighted,cox_kasurv,weibull_aft,weibull_aft_weighted,weibull_aft_kasurv",
    )
    p.add_argument("--rho-list", type=str, default="1.0,0.9,0.7,0.5")
    p.add_argument("--lam-grid", type=str, default="0.001,0.003,0.01,0.03,0.1,0.3,0.5,1.0")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=5.0)
    p.add_argument("--baseline-hazard", type=float, default=0.02)
    p.add_argument("--censoring-hazard", type=float, default=0.01)
    p.add_argument("--noise-kind", type=str, default="uniform", choices=["uniform", "normal"])
    p.add_argument("--ibs-num-times", type=int, default=15)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--output-summary-csv", type=str, default="results/simulation_summary.csv")
    p.add_argument("--output-summary-png", type=str, default="results/simulation_summary.png")
    p.add_argument("--output-raw-csv", type=str, default="results/simulation_raw.csv")
    p.add_argument("--output-metadata", type=str, default="results/simulation_metadata.json")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    raw_path = Path(args.output_raw_csv)
    summary_path = Path(args.output_summary_csv)
    png_path = Path(args.output_summary_png)
    metadata_path = Path(args.output_metadata)

    if args.summary_only:
        if not raw_path.exists():
            raise FileNotFoundError("No existing raw CSV found for --summary-only.")
        summary = summarize_dataframe(pd.read_csv(raw_path))
        save_summary_csv(summary, summary_path)
        print(f"Saved summary to: {args.output_summary_csv}")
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

    if raw_path.exists():
        raw_path.unlink()

    records, metadata = run_experiment(args, raw_output_path=raw_path)
    if raw_path.exists() and raw_path.stat().st_size > 0:
        raw_df = pd.read_csv(raw_path)
        summary = summarize_dataframe(raw_df)
    else:
        summary = summarize_records(records)
        save_records_csv(records, raw_path)
    save_summary_csv(summary, summary_path)
    saved_pngs = save_summary_png(summary, png_path)
    save_metadata(metadata, metadata_path)
    print(f"Saved raw results to: {args.output_raw_csv}")
    print(f"Saved summary to: {args.output_summary_csv}")
    print("Saved summary figures:")
    for path in saved_pngs:
        print(path)
    print(f"Saved metadata to: {args.output_metadata}")


if __name__ == "__main__":
    main()
