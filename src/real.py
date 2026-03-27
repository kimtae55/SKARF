#!/usr/bin/env python3
"""Real-data survival benchmark entrypoint.

This benchmark evaluates:
1) Multiple training-size regimes via an n-grid on real cohorts.
2) Multiple penalty types via l1-ratio grids (ridge / elastic-net / lasso).
3) Multiple model families: Cox PH, Weibull AFT, and tree-based survival
   models, together with adaptive-lasso and weighted variants where available.
4) The same IPCW C-index / IBS metric stack used in simulation.

Currently implemented:
- ADNI baseline dataset: data/ADNI/adni_baseline_imputed.csv
- METABRIC baseline dataset: data/METABRIC/metabric_baseline_imputed.csv
- NKI70 baseline dataset: data/NKI70/nki70_baseline.csv

Common local runs:
1) Full local experiment:
   python src/real.py --datasets adni --models coxph,coxph_adaptive_lasso,weibullaft,weibullaft_adaptive_lasso,coxph_weighted,weibullaft_weighted,trees,trees_weighted --n-grid 100,200,300,500 --l1-ratio-grid 0.0,0.5,1.0 --lam-grid 0.001,0.01,0.1,0.5,1,5,10 --cv-folds 5 --n-repeats 10 --llm-results-path results/llm_results.json --adni-path data/ADNI/adni_baseline_imputed.csv

2) Rebuild summary CSV from an existing raw CSV:
   python src/real.py --summary-only

3) Rebuild summary figures from an existing summary or raw CSV:
   python src/real.py --plot-only

Shard/HPC workflow:
1) Submit a Slurm array for the full ADNI experiment:
   ./submit_real_array.sh 48 --datasets adni --models coxph,coxph_adaptive_lasso,weibullaft,weibullaft_adaptive_lasso,coxph_weighted,weibullaft_weighted,trees,trees_weighted --n-grid 100,200,300,500 --l1-ratio-grid 0.0,0.5,1.0 --lam-grid 0.001,0.01,0.1,0.5,1,5,10 --cv-folds 5 --n-repeats 10 --llm-results-path results/llm_results.json --adni-path data/ADNI/adni_baseline_imputed.csv

2) Merge shard CSVs and rebuild final outputs after jobs complete:
   sbatch slurm/finalize_real_results.sbatch /scratch/$USER/KASurv/results/real_run_YYYYMMDD_HHMMSS

How sharding works:
- The full outer loop is the Cartesian product of (dataset, repeat, scenario).
- shard-count is the number of partitions of that outer loop.
- shard-index selects one partition in [0, shard-count).
- Each shard still runs all requested models / l1-ratios for its assigned
  (dataset, repeat, scenario) work items.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from coxph import fit_coxph_adaptive_lasso_model, fit_coxph_model
from forest import fit_tree_survival_model
from simulation import evaluate_model, evaluation_time_grid, kfold_indices, standardize_train_test
from weibullaft import fit_weibullaft_adaptive_lasso_model, fit_weibullaft_model


DEFAULT_DATASET_PATHS: Dict[str, str] = {
    "adni": "data/ADNI/adni_baseline_imputed.csv",
    "metabric": "data/METABRIC/metabric_baseline_imputed.csv",
    "nki70": "data/NKI70/nki70_baseline.csv",
}

ADNI_LABEL_COLUMNS = {"PTID", "duration", "event"}
ADNI_CATEGORICAL_COLUMNS = ["PTGENDER", "PTETHCAT", "PTRACCAT", "PTMARRY"]


@dataclass
class LlmPenaltyRecord:
    dataset: str
    model_key: str
    features: List[str]
    scores: List[float]
    penalties: List[float]
    error: str


@dataclass(frozen=True)
class RealScenario:
    name: str
    dataset: str
    train_size: int
    total_samples: int


@dataclass
class RealResult:
    dataset: str
    scenario: str
    split: int
    seed: int
    model_name: str
    l1_ratio: str
    best_lambda: str
    cindex_ipcw: float
    ibs: float
    n_train: int
    n_test: int
    n_features: int
    n_events_train: int
    n_events_test: int
    status: str
    error: str


RAW_FIELDNAMES = [field.name for field in RealResult.__dataclass_fields__.values()]


def build_work_items(
    scenarios_by_dataset: Dict[str, Sequence[RealScenario]],
    repeat_seeds: Sequence[int],
    dataset_order: Sequence[str],
    shard_index: int = 0,
    shard_count: int = 1,
) -> List[Tuple[str, int, int, RealScenario]]:
    if shard_count < 1:
        raise ValueError("shard-count must be >= 1")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError("shard-index must satisfy 0 <= shard-index < shard-count")

    items: List[Tuple[str, int, int, RealScenario]] = []
    flat_idx = 0
    for rep_idx, rep_seed in enumerate(repeat_seeds):
        for dataset_name in dataset_order:
            for scenario in scenarios_by_dataset.get(dataset_name, []):
                if flat_idx % shard_count == shard_index:
                    items.append((dataset_name, rep_idx, int(rep_seed), scenario))
                flat_idx += 1
    return items


class RealProgress:
    def __init__(self, total: int, enabled: bool = True) -> None:
        self.total = max(1, int(total))
        self.done = 0
        self.enabled = enabled

    def update(self, n: int = 1) -> None:
        if not self.enabled:
            return
        self.done = min(self.total, self.done + int(n))
        width = 24
        frac = self.done / self.total
        filled = int(width * frac)
        bar = "[" + ("#" * filled) + ("." * (width - filled)) + "]"
        print(f"\rRun {bar} {self.done}/{self.total}", end="", flush=True)

    def close(self) -> None:
        if self.enabled:
            print("", flush=True)


def parse_name_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def parse_float_list(value: str) -> List[float]:
    return [float(v.strip()) for v in value.split(",") if v.strip()]


def append_record_csv(record: RealResult, output_path: Path) -> None:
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


def save_summary_csv(summary: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False, float_format="%.4f")


def save_metadata(metadata: Dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2) + "\n")


def summarize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    group_cols = ["dataset", "scenario", "model_name", "l1_ratio", "n_train", "n_test", "n_features", "status"]
    summary = (
        df.groupby(group_cols, dropna=False)
        .agg(
            cindex_ipcw_mean=("cindex_ipcw", "mean"),
            cindex_ipcw_std=("cindex_ipcw", "std"),
            ibs_mean=("ibs", "mean"),
            ibs_std=("ibs", "std"),
            n_events_train_mean=("n_events_train", "mean"),
            n_events_test_mean=("n_events_test", "mean"),
            n_runs=("split", "count"),
        )
        .reset_index()
    )
    return summary


def penalty_label(l1_ratio: str) -> str:
    if str(l1_ratio) == "na":
        return "na"
    value = float(l1_ratio)
    if abs(value - 0.0) < 1e-8:
        return "ridge"
    if abs(value - 1.0) < 1e-8:
        return "lasso"
    return f"elastic-net ({value:.1f})"


def family_label(model_name: str) -> str:
    if model_name.startswith("coxph"):
        return "Cox"
    if model_name.startswith("weibullaft"):
        return "Weibull AFT"
    if model_name.startswith("trees"):
        return "Trees"
    return model_name


def method_label(model_name: str) -> str:
    if "adaptive_lasso" in model_name:
        return "adaptive_lasso"
    if model_name.endswith("_weighted"):
        return "weighted"
    if model_name in {"coxph", "weibullaft", "trees"}:
        return "baseline"
    return model_name


def method_style(method: str) -> tuple[str, str]:
    if method == "baseline":
        return "#2c7fb8", "-"
    if method == "weighted":
        return "#d95f0e", "-"
    if method == "adaptive_lasso":
        return "#238443", "--"
    return "#636363", "--"


def save_summary_png_single(summary: pd.DataFrame, output_path: Path, title_suffix: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No real-data results available.", ha="center", va="center")
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    plot_df = summary.copy()
    plot_df["family"] = plot_df["model_name"].map(family_label)
    plot_df["method"] = plot_df["model_name"].map(method_label)
    families = sorted(plot_df["family"].unique().tolist(), key=lambda x: {"Cox": 0, "Weibull AFT": 1}.get(x, 99))
    panel_specs = [
        ("cindex_ipcw_mean", "IPCW C-index vs training n", "IPCW C-index"),
        ("ibs_mean", "IBS vs training n", "IBS"),
    ]

    fig, axes = plt.subplots(len(families), 2, figsize=(12, 4.2 * len(families)), constrained_layout=False)
    if len(families) == 1:
        axes = np.asarray([axes])

    legend_handles = {}
    method_order = ["baseline", "adaptive_lasso", "weighted"]

    for row_idx, family in enumerate(families):
        family_df = plot_df[plot_df["family"] == family]
        for col_idx, (y_col, title, y_label) in enumerate(panel_specs):
            ax = axes[row_idx, col_idx]
            agg = (
                family_df.groupby(["n_train", "method"], dropna=False)[y_col]
                .mean()
                .reset_index()
                .sort_values(["n_train", "method"])
            )
            for method in method_order:
                sub = agg[agg["method"] == method]
                if sub.empty:
                    continue
                color, linestyle = method_style(method)
                (line,) = ax.plot(
                    sub["n_train"].to_numpy(),
                    sub[y_col].to_numpy(),
                    marker="o",
                    linewidth=2.0,
                    markersize=4,
                    color=color,
                    linestyle=linestyle,
                    label=method,
                )
                legend_handles.setdefault(method, line)
            if row_idx == 0:
                ax.set_title(title)
            ax.set_xlabel("training n")
            ax.set_ylabel(f"{family}\n{y_label}" if col_idx == 0 else y_label)
            ax.grid(alpha=0.22, linewidth=0.6)

    train_sizes = sorted(plot_df["n_train"].unique().tolist())
    fig.suptitle(f"Real-Data Summary\n{title_suffix}, train sizes={train_sizes}", y=0.98)
    ordered_methods = [m for m in method_order if m in legend_handles]
    fig.legend(
        [legend_handles[m] for m in ordered_methods],
        ordered_methods,
        loc="lower center",
        ncol=max(1, len(ordered_methods)),
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.subplots_adjust(bottom=0.16, top=0.90, wspace=0.28, hspace=0.36)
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
    summary = summary.copy()
    summary["l1_ratio_key"] = summary["l1_ratio"].astype(str)
    setting_df = summary[["dataset", "l1_ratio", "l1_ratio_key"]].drop_duplicates().sort_values(
        ["dataset", "l1_ratio_key"]
    )
    for row in setting_df.itertuples(index=False):
        dataset_name = str(row.dataset)
        l1_ratio = str(row.l1_ratio_key)
        subset = summary[(summary["dataset"] == dataset_name) & (summary["l1_ratio_key"] == l1_ratio)].copy()
        if subset.empty:
            continue
        penalty_slug = penalty_label(l1_ratio).replace(" ", "_").replace("(", "").replace(")", "").replace(".", "p")
        setting_path = parent / f"{stem}_{dataset_name}_{penalty_slug}{suffix}"
        save_summary_png_single(subset, setting_path, f"Dataset={dataset_name}, penalty={penalty_label(l1_ratio)}")
        saved_paths.append(setting_path)
    return saved_paths


def load_adni_baseline(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")].copy()
    required = {"duration", "event"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"ADNI baseline file is missing required columns: {sorted(missing)}")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce").astype(int)
    return df


def get_dataset_feature_schema(dataset_name: str, df: pd.DataFrame) -> tuple[List[str], List[str]]:
    if dataset_name == "adni":
        categorical_cols = [col for col in ADNI_CATEGORICAL_COLUMNS if col in df.columns]
        numerical_cols = [
            col
            for col in df.columns
            if col not in ADNI_LABEL_COLUMNS and col not in categorical_cols
        ]
        return categorical_cols, numerical_cols

    feature_columns = [col for col in df.columns if col not in {"duration", "event"}]
    categorical_cols = [col for col in feature_columns if not pd.api.types.is_numeric_dtype(df[col])]
    numerical_cols = [col for col in feature_columns if col not in categorical_cols]
    return categorical_cols, numerical_cols


def load_generic_survival_csv(dataset_name: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{dataset_name.upper()} dataset file not found at {path}.")
    df = pd.read_csv(path, low_memory=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")].copy()
    required = {"duration", "event"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{dataset_name.upper()} file is missing required columns: {sorted(missing)}")
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce").astype(int)
    return df


def load_real_dataset(dataset_name: str, path: Path) -> pd.DataFrame:
    if dataset_name == "adni":
        return load_adni_baseline(path)
    if dataset_name in {"metabric", "nki70"}:
        return load_generic_survival_csv(dataset_name, path)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def normalize_dataset_name(name: str) -> str:
    return str(name).strip().lower()


def load_llm_penalty_records(path: Path) -> Dict[str, LlmPenaltyRecord]:
    if not path.exists():
        raise FileNotFoundError(f"LLM results file not found at {path}")

    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise ValueError("LLM results file must contain a JSON list of dataset records.")

    records: Dict[str, LlmPenaltyRecord] = {}
    for item in payload:
        if not isinstance(item, dict):
            continue
        dataset_name = normalize_dataset_name(item.get("dataset", ""))
        if not dataset_name:
            continue
        raw_features = item.get("features", [])
        raw_scores = item.get("scores", item.get("probabilities", []))
        raw_penalties = item.get("penalties", [])
        if not isinstance(raw_features, list):
            raw_features = []
        if not isinstance(raw_scores, list):
            raw_scores = []
        if not isinstance(raw_penalties, list):
            raw_penalties = []

        features = [str(x).strip() for x in raw_features if str(x).strip()]
        scores: List[float] = []
        penalties: List[float] = []
        for idx in range(len(features)):
            if idx < len(raw_scores):
                value = raw_scores[idx]
                try:
                    score = float(value)
                except (TypeError, ValueError):
                    score = 0.0
                if not np.isfinite(score):
                    score = 0.0
                score = max(0.0, min(1.0, float(score)))
                penalty = 1.0 - score
            elif idx < len(raw_penalties):
                value = raw_penalties[idx]
                try:
                    penalty = float(value)
                except (TypeError, ValueError):
                    penalty = 1.0
                if not np.isfinite(penalty):
                    penalty = 1.0
                penalty = max(0.0, min(1.0, float(penalty)))
                score = 1.0 - penalty
            else:
                score = 0.0
                penalty = 1.0
            scores.append(float(score))
            penalties.append(float(penalty))

        records[dataset_name] = LlmPenaltyRecord(
            dataset=dataset_name,
            model_key=str(item.get("model_key", "")).strip(),
            features=features,
            scores=scores,
            penalties=penalties,
            error=str(item.get("error", "") or ""),
        )
    return records


def split_train_test_indices(
    n_total: int,
    train_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    perm = rng.permutation(n_total)
    n_train = max(2, min(int(train_size), n_total - 1))
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]
    return train_idx, test_idx


def preprocess_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_cols: Sequence[str],
    numerical_cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    feature_columns = list(numerical_cols) + list(categorical_cols)
    x_train = train_df.loc[:, feature_columns].copy()
    x_test = test_df.loc[:, feature_columns].copy()

    if numerical_cols:
        train_num = x_train.loc[:, numerical_cols].apply(pd.to_numeric, errors="coerce")
        test_num = x_test.loc[:, numerical_cols].apply(pd.to_numeric, errors="coerce")
    else:
        train_num = pd.DataFrame(index=x_train.index)
        test_num = pd.DataFrame(index=x_test.index)

    if categorical_cols:
        train_cat_frames: List[pd.DataFrame] = []
        test_cat_frames: List[pd.DataFrame] = []
        cat_sources: List[str] = []
        for col in categorical_cols:
            train_col = x_train[col].astype(str)
            test_col = x_test[col].astype(str)
            train_dummy = pd.get_dummies(train_col, prefix=col, prefix_sep="__", dummy_na=False)
            test_dummy = pd.get_dummies(test_col, prefix=col, prefix_sep="__", dummy_na=False)
            test_dummy = test_dummy.reindex(columns=train_dummy.columns, fill_value=0.0)
            train_cat_frames.append(train_dummy)
            test_cat_frames.append(test_dummy)
            cat_sources.extend([col] * train_dummy.shape[1])
        train_cat = pd.concat(train_cat_frames, axis=1) if train_cat_frames else pd.DataFrame(index=x_train.index)
        test_cat = pd.concat(test_cat_frames, axis=1) if test_cat_frames else pd.DataFrame(index=x_test.index)
    else:
        train_cat = pd.DataFrame(index=x_train.index)
        test_cat = pd.DataFrame(index=x_test.index)
        cat_sources = []

    train_final = pd.concat([train_num, train_cat], axis=1)
    test_final = pd.concat([test_num, test_cat], axis=1)
    test_final = test_final.reindex(columns=train_final.columns, fill_value=0.0)

    x_train_arr, x_test_arr, _, _ = standardize_train_test(
        train_final.to_numpy(dtype=float),
        test_final.to_numpy(dtype=float),
    )
    feature_names = train_final.columns.tolist()
    feature_sources = list(numerical_cols) + list(cat_sources)
    return x_train_arr, x_test_arr, feature_names, feature_sources


def build_penalty_vector(
    raw_feature_columns: Sequence[str],
    feature_sources: Sequence[str],
    llm_record: LlmPenaltyRecord,
) -> np.ndarray:
    penalty_by_feature = {
        feature: float(llm_record.penalties[idx])
        for idx, feature in enumerate(llm_record.features)
        if idx < len(llm_record.penalties)
    }
    overlap = len(set(raw_feature_columns).intersection(penalty_by_feature))
    if overlap == 0:
        raise ValueError(
            f"No overlapping LLM penalty features found for dataset '{llm_record.dataset}'. "
            "Check the JSON feature names against the raw dataset columns."
        )
    weights = [float(penalty_by_feature.get(source, 1.0)) for source in feature_sources]
    return np.asarray(weights, dtype=float)


def fit_real_model(
    model_name: str,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    lam: Optional[float],
    l1_ratio: Optional[float],
    feature_names: Sequence[str],
    penalty_weights: Optional[np.ndarray] = None,
):
    base_penalty_weights = np.ones(x_train.shape[1], dtype=float)
    if penalty_weights is not None:
        base_penalty_weights = np.asarray(penalty_weights, dtype=float)

    if model_name in {"coxph", "coxph_weighted"}:
        assert lam is not None and l1_ratio is not None
        return fit_coxph_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=float(lam),
            l1_ratio=float(l1_ratio),
            penalty_weights=base_penalty_weights,
            feature_names=list(feature_names),
            weighted=(model_name == "coxph_weighted"),
        )
    if model_name == "coxph_adaptive_lasso":
        assert lam is not None
        return fit_coxph_adaptive_lasso_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=float(lam),
            feature_names=list(feature_names),
        )
    if model_name in {"weibullaft", "weibullaft_weighted"}:
        assert lam is not None and l1_ratio is not None
        return fit_weibullaft_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=float(lam),
            l1_ratio=float(l1_ratio),
            penalty_weights=base_penalty_weights,
            feature_names=list(feature_names),
            weighted=(model_name == "weibullaft_weighted"),
        )
    if model_name == "weibullaft_adaptive_lasso":
        assert lam is not None
        return fit_weibullaft_adaptive_lasso_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            lam=float(lam),
            feature_names=list(feature_names),
        )
    if model_name in {"trees", "trees_weighted"}:
        return fit_tree_survival_model(
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            feature_names=list(feature_names),
            penalty_weights=base_penalty_weights,
            weighted=(model_name == "trees_weighted"),
        )
    raise ValueError(f"Unsupported model: {model_name}")


def tune_lambda_real(
    model_name: str,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    l1_ratio: float,
    feature_names: Sequence[str],
    penalty_weights: Optional[np.ndarray],
    lam_grid: Sequence[float],
    cv_folds: int,
    ibs_num_times: int,
    rng: np.random.Generator,
) -> float:
    best_lambda = float(lam_grid[0])
    best_score = -np.inf
    folds = kfold_indices(x_train.shape[0], cv_folds, rng)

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

            x_tr = x_train[tr_idx]
            x_va = x_train[va_idx]
            t_tr = time_train[tr_idx]
            t_va = time_train[va_idx]
            e_tr = event_train[tr_idx]
            e_va = event_train[va_idx]
            time_grid = evaluation_time_grid(t_tr, e_tr, t_va, ibs_num_times)
            try:
                fitted = fit_real_model(
                    model_name,
                    x_tr,
                    t_tr,
                    e_tr,
                    lam=float(lam),
                    l1_ratio=float(l1_ratio),
                    feature_names=feature_names,
                    penalty_weights=penalty_weights,
                )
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
        return float(lam_grid[-1])
    return best_lambda


def make_result(
    *,
    dataset: str,
    scenario: str,
    split: int,
    seed: int,
    model_name: str,
    l1_ratio: Optional[float],
    best_lambda: Optional[float],
    cindex_ipcw: float,
    ibs: float,
    n_train: int,
    n_test: int,
    n_features: int,
    n_events_train: int,
    n_events_test: int,
    status: str,
    error: str = "",
) -> RealResult:
    return RealResult(
        dataset=dataset,
        scenario=scenario,
        split=int(split),
        seed=int(seed),
        model_name=model_name,
        l1_ratio="na" if l1_ratio is None else f"{float(l1_ratio):.2f}",
        best_lambda="na" if best_lambda is None else f"{float(best_lambda):g}",
        cindex_ipcw=float(cindex_ipcw),
        ibs=float(ibs),
        n_train=int(n_train),
        n_test=int(n_test),
        n_features=int(n_features),
        n_events_train=int(n_events_train),
        n_events_test=int(n_events_test),
        status=status,
        error=error,
    )


def build_scenarios(dataset_name: str, n_total: int, args: argparse.Namespace) -> List[RealScenario]:
    train_sizes = sorted(set(int(x) for x in parse_name_list(args.n_grid)))
    scenarios: List[RealScenario] = []
    for n_train in train_sizes:
        if n_train <= 1 or n_train >= n_total:
            continue
        scenarios.append(
            RealScenario(
                name=f"{dataset_name}_ntrain{int(n_train)}_N{int(n_total)}",
                dataset=dataset_name,
                train_size=int(n_train),
                total_samples=int(n_total),
            )
        )
    return scenarios


def print_run_status(
    *,
    scenario: RealScenario,
    model_name: str,
    l1_ratio: float,
    used_lambda: float,
    converged: bool,
) -> None:
    parts = [
        f"scenario={scenario.name}",
        f"model={model_name}",
        f"l1_ratio={l1_ratio:.2f}",
        f"lambda={used_lambda:g}",
        f"converged={'yes' if converged else 'no'}",
    ]
    print("[run] " + " ".join(parts), file=sys.stderr, flush=True)


def run_benchmark(
    *,
    loaded_datasets: Dict[str, pd.DataFrame],
    scenarios_by_dataset: Dict[str, Sequence[RealScenario]],
    args: argparse.Namespace,
    raw_output_path: Path,
    llm_penalty_records: Dict[str, LlmPenaltyRecord],
) -> List[RealResult]:
    rng_master = np.random.default_rng(args.seed)
    split_seeds = [int(x) for x in rng_master.integers(0, 2**32 - 1, size=args.n_repeats)]
    dataset_order = parse_name_list(args.datasets)
    work_items = build_work_items(
        scenarios_by_dataset=scenarios_by_dataset,
        repeat_seeds=split_seeds,
        dataset_order=dataset_order,
        shard_index=int(args.shard_index),
        shard_count=int(args.shard_count),
    )
    models = parse_name_list(args.models)
    lam_grid = sorted(set(parse_float_list(args.lam_grid)))
    l1_ratio_values = sorted(set(parse_float_list(args.l1_ratio_grid)))
    ratio_tuned_models = {"coxph", "weibullaft", "coxph_weighted", "weibullaft_weighted"}
    adaptive_models = {"coxph_adaptive_lasso", "weibullaft_adaptive_lasso"}
    runs_per_item = sum((len(l1_ratio_values) if m in ratio_tuned_models else 1) for m in models)
    progress = RealProgress(len(work_items) * runs_per_item, enabled=(not args.no_progress))
    records: List[RealResult] = []

    try:
        for dataset_name, split_idx, split_seed, scenario in work_items:
            df = loaded_datasets[dataset_name]
            categorical_cols, numerical_cols = get_dataset_feature_schema(dataset_name, df)
            feature_columns = list(numerical_cols) + list(categorical_cols)
            llm_record = llm_penalty_records.get(normalize_dataset_name(dataset_name))
            scenario_idx = next(
                idx for idx, current in enumerate(scenarios_by_dataset[dataset_name]) if current.name == scenario.name
            )
            split_tag = split_idx * len(scenarios_by_dataset[dataset_name]) + scenario_idx
            rng = np.random.default_rng(split_seed + scenario_idx)
            train_idx, test_idx = split_train_test_indices(df.shape[0], scenario.train_size, rng)
            train_df = df.iloc[train_idx].reset_index(drop=True)
            test_df = df.iloc[test_idx].reset_index(drop=True)
            if train_df["event"].sum() == 0 or test_df["event"].sum() == 0:
                progress.update(runs_per_item)
                continue

            x_train, x_test, feature_names, feature_sources = preprocess_train_test(
                train_df,
                test_df,
                categorical_cols,
                numerical_cols,
            )
            t_train = train_df["duration"].to_numpy(dtype=float)
            e_train = train_df["event"].to_numpy(dtype=bool)
            t_test = test_df["duration"].to_numpy(dtype=float)
            e_test = test_df["event"].to_numpy(dtype=bool)
            time_grid = evaluation_time_grid(t_train, e_train, t_test, args.ibs_num_times)
            penalty_weights: Optional[np.ndarray] = None
            if llm_record is not None:
                penalty_weights = build_penalty_vector(feature_columns, feature_sources, llm_record)

            for model_name in models:
                if model_name in ratio_tuned_models:
                    for l1_ratio in l1_ratio_values:
                        best_lambda: Optional[float] = None
                        try:
                            model_penalty_weights = penalty_weights if model_name.endswith("_weighted") else None
                            if model_name.endswith("_weighted") and llm_record is None:
                                raise ValueError(
                                    f"No LLM penalty record found for dataset '{dataset_name}' in {args.llm_results_path}."
                                )
                            best_lambda = tune_lambda_real(
                                model_name=model_name,
                                x_train=x_train,
                                time_train=t_train,
                                event_train=e_train,
                                l1_ratio=float(l1_ratio),
                                feature_names=feature_names,
                                penalty_weights=model_penalty_weights,
                                lam_grid=lam_grid,
                                cv_folds=args.cv_folds,
                                ibs_num_times=args.ibs_num_times,
                                rng=np.random.default_rng(rng.integers(0, 2**32 - 1)),
                            )
                            fitted = fit_real_model(
                                model_name,
                                x_train,
                                t_train,
                                e_train,
                                lam=best_lambda,
                                l1_ratio=float(l1_ratio),
                                feature_names=feature_names,
                                penalty_weights=model_penalty_weights,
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
                            record = make_result(
                                dataset=dataset_name,
                                scenario=scenario.name,
                                split=split_tag,
                                seed=split_seed,
                                model_name=model_name,
                                l1_ratio=float(l1_ratio),
                                best_lambda=best_lambda,
                                cindex_ipcw=cindex,
                                ibs=ibs,
                                n_train=train_df.shape[0],
                                n_test=test_df.shape[0],
                                n_features=len(feature_names),
                                n_events_train=int(e_train.sum()),
                                n_events_test=int(e_test.sum()),
                                status="ok",
                            )
                        except Exception as exc:
                            record = make_result(
                                dataset=dataset_name,
                                scenario=scenario.name,
                                split=split_tag,
                                seed=split_seed,
                                model_name=model_name,
                                l1_ratio=float(l1_ratio),
                                best_lambda=None,
                                cindex_ipcw=float("nan"),
                                ibs=float("nan"),
                                n_train=train_df.shape[0],
                                n_test=test_df.shape[0],
                                n_features=len(feature_names),
                                n_events_train=int(e_train.sum()),
                                n_events_test=int(e_test.sum()),
                                status="error",
                                error=f"{type(exc).__name__}: {str(exc)}",
                            )
                        used_lambda = float(best_lambda) if best_lambda is not None else float(lam_grid[-1])
                        print_run_status(
                            scenario=scenario,
                            model_name=model_name,
                            l1_ratio=float(l1_ratio),
                            used_lambda=used_lambda,
                            converged=(record.status == "ok"),
                        )
                        records.append(record)
                        append_record_csv(record, raw_output_path)
                        progress.update()
                elif model_name in adaptive_models:
                    best_lambda: Optional[float] = None
                    try:
                        best_lambda = tune_lambda_real(
                            model_name=model_name,
                            x_train=x_train,
                            time_train=t_train,
                            event_train=e_train,
                            l1_ratio=1.0,
                            feature_names=feature_names,
                            penalty_weights=None,
                            lam_grid=lam_grid,
                            cv_folds=args.cv_folds,
                            ibs_num_times=args.ibs_num_times,
                            rng=np.random.default_rng(rng.integers(0, 2**32 - 1)),
                        )
                        fitted = fit_real_model(
                            model_name,
                            x_train,
                            t_train,
                            e_train,
                            lam=best_lambda,
                            l1_ratio=1.0,
                            feature_names=feature_names,
                            penalty_weights=None,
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
                        record = make_result(
                            dataset=dataset_name,
                            scenario=scenario.name,
                            split=split_tag,
                            seed=split_seed,
                            model_name=model_name,
                            l1_ratio=1.0,
                            best_lambda=best_lambda,
                            cindex_ipcw=cindex,
                            ibs=ibs,
                            n_train=train_df.shape[0],
                            n_test=test_df.shape[0],
                            n_features=len(feature_names),
                            n_events_train=int(e_train.sum()),
                            n_events_test=int(e_test.sum()),
                            status="ok",
                        )
                    except Exception as exc:
                        record = make_result(
                            dataset=dataset_name,
                            scenario=scenario.name,
                            split=split_tag,
                            seed=split_seed,
                            model_name=model_name,
                            l1_ratio=1.0,
                            best_lambda=None,
                            cindex_ipcw=float("nan"),
                            ibs=float("nan"),
                            n_train=train_df.shape[0],
                            n_test=test_df.shape[0],
                            n_features=len(feature_names),
                            n_events_train=int(e_train.sum()),
                            n_events_test=int(e_test.sum()),
                            status="error",
                            error=f"{type(exc).__name__}: {str(exc)}",
                        )
                    used_lambda = float(best_lambda) if best_lambda is not None else float(lam_grid[-1])
                    print_run_status(
                        scenario=scenario,
                        model_name=model_name,
                        l1_ratio=1.0,
                        used_lambda=used_lambda,
                        converged=(record.status == "ok"),
                    )
                    records.append(record)
                    append_record_csv(record, raw_output_path)
                    progress.update()
                else:
                    try:
                        fitted = fit_real_model(
                            model_name,
                            x_train,
                            t_train,
                            e_train,
                            lam=None,
                            l1_ratio=None,
                            feature_names=feature_names,
                            penalty_weights=None,
                        )
                        cindex, ibs = evaluate_model(fitted, x_train, t_train, e_train, x_test, t_test, e_test, time_grid)
                        record = make_result(
                            dataset=dataset_name,
                            scenario=scenario.name,
                            split=split_tag,
                            seed=split_seed,
                            model_name=model_name,
                            l1_ratio=None,
                            best_lambda=None,
                            cindex_ipcw=cindex,
                            ibs=ibs,
                            n_train=train_df.shape[0],
                            n_test=test_df.shape[0],
                            n_features=len(feature_names),
                            n_events_train=int(e_train.sum()),
                            n_events_test=int(e_test.sum()),
                            status="ok",
                        )
                    except Exception as exc:
                        record = make_result(
                            dataset=dataset_name,
                            scenario=scenario.name,
                            split=split_tag,
                            seed=split_seed,
                            model_name=model_name,
                            l1_ratio=None,
                            best_lambda=None,
                            cindex_ipcw=float("nan"),
                            ibs=float("nan"),
                            n_train=train_df.shape[0],
                            n_test=test_df.shape[0],
                            n_features=len(feature_names),
                            n_events_train=int(e_train.sum()),
                            n_events_test=int(e_test.sum()),
                            status="error",
                            error=f"{type(exc).__name__}: {str(exc)}",
                        )
                    records.append(record)
                    append_record_csv(record, raw_output_path)
                    progress.update()
    finally:
        progress.close()

    return records


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-data survival benchmark for ADNI/METABRIC/NKI70.")
    p.add_argument("--datasets", type=str, default="adni")
    p.add_argument(
        "--models",
        type=str,
        default="coxph,coxph_adaptive_lasso,weibullaft,weibullaft_adaptive_lasso,coxph_weighted,weibullaft_weighted,trees,trees_weighted",
    )
    p.add_argument("--n-grid", type=str, default="100,200,300,500")
    p.add_argument("--lam-grid", type=str, default="0.001,0.01,0.1,0.5,1,5")
    p.add_argument("--l1-ratio-grid", type=str, default="0.0,0.5,1.0")
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--n-repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ibs-num-times", type=int, default=15)
    p.add_argument("--llm-results-path", type=str, default="results/llm_results.json")
    p.add_argument("--raw-only", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--output-raw-csv", type=str, default="results/real_raw.csv")
    p.add_argument("--output-summary-csv", type=str, default="results/real_summary.csv")
    p.add_argument("--output-summary-png", type=str, default="results/real_summary.png")
    p.add_argument("--output-metadata", type=str, default="results/real_metadata.json")
    for dataset_name, default_path in DEFAULT_DATASET_PATHS.items():
        p.add_argument(f"--{dataset_name}-path", type=str, default=default_path)
    return p


def resolve_real_output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    default_raw = "results/real_raw.csv"
    default_summary = "results/real_summary.csv"
    default_png = "results/real_summary.png"
    default_meta = "results/real_metadata.json"

    use_timestamp_dir = (
        (not args.summary_only)
        and (not args.plot_only)
        and args.output_raw_csv == default_raw
        and args.output_summary_csv == default_summary
        and args.output_summary_png == default_png
        and args.output_metadata == default_meta
    )

    if use_timestamp_dir:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path("results") / f"real_run_{stamp}"
        return (
            (run_dir / "real_raw.csv").expanduser().resolve(),
            (run_dir / "real_summary.csv").expanduser().resolve(),
            (run_dir / "real_summary.png").expanduser().resolve(),
            (run_dir / "real_metadata.json").expanduser().resolve(),
        )

    return (
        Path(args.output_raw_csv).expanduser().resolve(),
        Path(args.output_summary_csv).expanduser().resolve(),
        Path(args.output_summary_png).expanduser().resolve(),
        Path(args.output_metadata).expanduser().resolve(),
    )


def main() -> None:
    args = build_argparser().parse_args()
    raw_path, summary_path, png_path, metadata_path = resolve_real_output_paths(args)
    llm_results_path = Path(args.llm_results_path).expanduser().resolve()

    print("Output paths:")
    print(f"  raw: {raw_path}")
    print(f"  summary: {summary_path}")
    print(f"  summary_png: {png_path}")
    print(f"  metadata: {metadata_path}")
    print(f"  llm_results: {llm_results_path}")
    print(f"  run_dir: {raw_path.parent}")

    if args.summary_only:
        if not raw_path.exists():
            raise FileNotFoundError("No existing raw CSV found for --summary-only.")
        summary = summarize_dataframe(pd.read_csv(raw_path))
        save_summary_csv(summary, summary_path)
        save_metadata(
            {
                "summary_only": True,
                "source_raw_csv": str(raw_path),
                "shard_index": int(args.shard_index),
                "shard_count": int(args.shard_count),
            },
            metadata_path,
        )
        print(f"Saved summary to: {summary_path}")
        print(f"Saved metadata to: {metadata_path}")
        return

    if args.plot_only:
        if summary_path.exists():
            summary = pd.read_csv(summary_path)
        elif raw_path.exists():
            summary = summarize_dataframe(pd.read_csv(raw_path))
        else:
            raise FileNotFoundError("No existing summary or raw CSV found for --plot-only.")
        saved_pngs = save_summary_png(summary, png_path)
        for path in saved_pngs:
            print(f"Saved summary figure to: {path}")
        return

    if raw_path.exists():
        raw_path.unlink()
    initialize_raw_csv(raw_path)

    requested_datasets = parse_name_list(args.datasets)
    metadata: Dict[str, object] = {
        "seed": int(args.seed),
        "datasets": {},
        "models": parse_name_list(args.models),
        "n_grid": sorted(set(int(x) for x in parse_name_list(args.n_grid))),
        "lam_grid": sorted(set(parse_float_list(args.lam_grid))),
        "l1_ratio_grid": sorted(set(parse_float_list(args.l1_ratio_grid))),
        "cv_folds": int(args.cv_folds),
        "n_repeats": int(args.n_repeats),
        "llm_results_path": str(llm_results_path),
        "shard_index": int(args.shard_index),
        "shard_count": int(args.shard_count),
    }
    llm_penalty_records = load_llm_penalty_records(llm_results_path)
    metadata["llm_penalty_datasets"] = sorted(llm_penalty_records.keys())

    loaded_datasets: Dict[str, pd.DataFrame] = {}
    scenarios_by_dataset: Dict[str, List[RealScenario]] = {}
    for dataset_name in requested_datasets:
        path_attr = f"{dataset_name}_path"
        if not hasattr(args, path_attr):
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        dataset_path = Path(getattr(args, path_attr)).expanduser().resolve()
        metadata["datasets"][dataset_name] = {"path": str(dataset_path)}
        try:
            df = load_real_dataset(dataset_name, dataset_path)
            loaded_datasets[dataset_name] = df
            scenarios_by_dataset[dataset_name] = build_scenarios(dataset_name, df.shape[0], args)
            metadata["datasets"][dataset_name]["status"] = "loaded"
            metadata["datasets"][dataset_name]["n_rows"] = int(df.shape[0])
            metadata["datasets"][dataset_name]["n_columns"] = int(df.shape[1])
            metadata["datasets"][dataset_name]["n_scenarios"] = int(len(scenarios_by_dataset[dataset_name]))
            if normalize_dataset_name(dataset_name) in llm_penalty_records:
                metadata["datasets"][dataset_name]["llm_model_key"] = llm_penalty_records[
                    normalize_dataset_name(dataset_name)
                ].model_key
        except Exception as exc:
            metadata["datasets"][dataset_name]["status"] = "error"
            metadata["datasets"][dataset_name]["error"] = f"{type(exc).__name__}: {str(exc)}"
            print(f"[dataset error] {dataset_name}: {type(exc).__name__}: {exc}")

    records = run_benchmark(
        loaded_datasets=loaded_datasets,
        scenarios_by_dataset=scenarios_by_dataset,
        args=args,
        raw_output_path=raw_path,
        llm_penalty_records=llm_penalty_records,
    )

    if args.raw_only:
        save_metadata(metadata, metadata_path)
        print(f"Saved raw results to: {raw_path}")
        print(f"Saved metadata to: {metadata_path}")
        return

    if raw_path.exists() and raw_path.stat().st_size > 0:
        summary = summarize_dataframe(pd.read_csv(raw_path))
    else:
        summary = summarize_dataframe(pd.DataFrame([asdict(r) for r in records])) if records else pd.DataFrame()
    save_summary_csv(summary, summary_path)
    saved_pngs = save_summary_png(summary, png_path)
    save_metadata(metadata, metadata_path)
    print(f"Saved raw results to: {raw_path}")
    print(f"Saved summary to: {summary_path}")
    for path in saved_pngs:
        print(f"Saved summary figure to: {path}")
    print(f"Saved metadata to: {metadata_path}")


if __name__ == "__main__":
    main()
