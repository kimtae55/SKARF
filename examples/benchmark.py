from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm.auto import tqdm

from kasurv.stage4 import (
    CoxSurvivalModel,
    fit_adaptive_lasso_cox,
    fit_random_survival_forest,
    fit_weighted_random_survival_forest,
)

TIME_COL = "duration"
EVENT_COL = "event"
RESULTS_ROOT = Path("results/examples")
DEFAULT_BENCHMARK_DIR = RESULTS_ROOT / "benchmark"
VALID_MODELS = [
    "llm_ac",
    "llm_rsf",
    "ac",
    "rsf",
]
VALID_DATASETS = ["ADNI", "METABRIC", "NKI70"]
NON_FEATURE_COLUMNS_BY_DATASET = {
    "ADNI": {"PTID"},
    "METABRIC": set(),
    "NKI70": set(),
}
DEFAULT_WEIGHT_PATHS = {
    "ADNI": "data/ADNI/weights.json",
    "METABRIC": "data/METABRIC/weights.json",
    "NKI70": "data/NKI70/weights.json",
}


def load_dataset_data(dataset: str, csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    dataset = dataset.upper()
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    df = pd.read_csv(csv_path, low_memory=False)
    non_feature = set(NON_FEATURE_COLUMNS_BY_DATASET.get(dataset, set())) | {TIME_COL, EVENT_COL}
    feature_names = [col for col in df.columns if col not in non_feature]
    work = df[feature_names + [TIME_COL, EVENT_COL]].copy()
    work = work.dropna(axis=0).reset_index(drop=True)
    return work, feature_names


def cindex(event: np.ndarray, time: np.ndarray, risk: np.ndarray) -> float:
    try:
        from sksurv.metrics import concordance_index_censored
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-survival is required. Install it with: pip install scikit-survival") from exc
    return float(concordance_index_censored(event.astype(bool), time.astype(float), risk.astype(float))[0])


def integrated_brier(
    model,
    x_test: np.ndarray,
    event_train: np.ndarray,
    time_train: np.ndarray,
    event_test: np.ndarray,
    time_test: np.ndarray,
    n_times: int = 100,
) -> float | None:
    try:
        from sksurv.metrics import integrated_brier_score
        from sksurv.util import Surv
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-survival is required. Install it with: pip install scikit-survival") from exc

    train_event_times = np.sort(np.unique(np.asarray(time_train, dtype=float)[np.asarray(event_train, dtype=bool)]))
    if train_event_times.size < 2:
        return None

    test_event_times = np.sort(np.unique(np.asarray(time_test, dtype=float)[np.asarray(event_test, dtype=bool)]))
    if test_event_times.size >= 2:
        lower = float(max(train_event_times.min(), test_event_times.min()))
        upper = float(min(train_event_times.max(), test_event_times.max()))
    else:
        lower = float(train_event_times.min())
        upper = float(train_event_times.max())

    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        return None

    times = np.linspace(lower, upper, int(n_times))
    surv_pred = model.predict_survival(x_test, times)
    y_train = Surv.from_arrays(event=np.asarray(event_train, dtype=bool), time=np.asarray(time_train, dtype=float))
    y_test = Surv.from_arrays(event=np.asarray(event_test, dtype=bool), time=np.asarray(time_test, dtype=float))
    return float(integrated_brier_score(y_train, y_test, surv_pred, times))


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_models(value: str | None) -> list[str]:
    if not value:
        return list(VALID_MODELS)
    items = [item.strip() for item in value.split(",") if item.strip()]
    invalid = sorted(set(items) - set(VALID_MODELS))
    if invalid:
        raise ValueError(f"Unknown model names: {', '.join(invalid)}")
    return items


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def normalize_custom_weights(raw: dict, feature_names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    penalty_weights = raw.get("penalty_weights", raw)
    feature_scores = raw.get("feature_scores", raw)
    penalty_map = {name: float(penalty_weights.get(name, 1.0)) for name in feature_names}
    score_map = {name: float(feature_scores.get(name, 0.0)) for name in feature_names}
    return penalty_map, score_map


def load_custom_weights(path: Path, feature_names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("Custom weight file must be a JSON object.")
    return normalize_custom_weights(payload, feature_names)


def get_categorical_columns(df: pd.DataFrame, feature_names: list[str]) -> list[str]:
    return [col for col in feature_names if not pd.api.types.is_numeric_dtype(df[col])]


def preprocess_for_forest(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, str]]:
    categorical_cols = set(get_categorical_columns(train_df, feature_names))
    x_train_parts: list[np.ndarray] = []
    x_test_parts: list[np.ndarray] = []
    transformed_to_original: dict[str, str] = {}

    for col in feature_names:
        if col in categorical_cols:
            train_values = train_df[col].astype(str)
            test_values = test_df[col].astype(str)
            categories = sorted(train_values.dropna().unique().tolist())
            train_codes = pd.Categorical(train_values, categories=categories).codes.astype(float)
            test_codes = pd.Categorical(test_values, categories=categories).codes.astype(float)
            x_train_parts.append(train_codes.reshape(-1, 1))
            x_test_parts.append(test_codes.reshape(-1, 1))
        else:
            x_train_parts.append(pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=float).reshape(-1, 1))
            x_test_parts.append(pd.to_numeric(test_df[col], errors="coerce").to_numpy(dtype=float).reshape(-1, 1))
        transformed_to_original[col] = col

    x_train = np.hstack(x_train_parts) if x_train_parts else np.empty((len(train_df), 0), dtype=float)
    x_test = np.hstack(x_test_parts) if x_test_parts else np.empty((len(test_df), 0), dtype=float)
    return x_train, x_test, list(feature_names), transformed_to_original


def preprocess_for_cox(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: list[str],
    penalty_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float] | None, dict[str, str]]:
    categorical_cols = set(get_categorical_columns(train_df, feature_names))
    transformed_train_parts: list[np.ndarray] = []
    transformed_test_parts: list[np.ndarray] = []
    transformed_names: list[str] = []
    transformed_penalty: dict[str, float] | None = {} if penalty_weights is not None else None
    transformed_to_original: dict[str, str] = {}

    for col in feature_names:
        base_penalty = float(penalty_weights.get(col, 1.0)) if penalty_weights is not None else None
        if col in categorical_cols:
            train_values = train_df[col].astype(str)
            test_values = test_df[col].astype(str)
            categories = sorted(train_values.dropna().unique().tolist())
            train_cat = pd.Categorical(train_values, categories=categories)
            test_cat = pd.Categorical(test_values, categories=categories)
            train_dummies = pd.get_dummies(train_cat, prefix=col, dtype=float)
            test_dummies = pd.get_dummies(test_cat, prefix=col, dtype=float)
            test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0.0)
            transformed_train_parts.append(train_dummies.to_numpy(dtype=float))
            transformed_test_parts.append(test_dummies.to_numpy(dtype=float))
            transformed_names.extend(train_dummies.columns.tolist())
            if transformed_penalty is not None:
                for dummy_col in train_dummies.columns:
                    transformed_penalty[dummy_col] = base_penalty
            for dummy_col in train_dummies.columns:
                transformed_to_original[dummy_col] = col
        else:
            train_values = pd.to_numeric(train_df[col], errors="coerce").astype(float)
            test_values = pd.to_numeric(test_df[col], errors="coerce").astype(float)
            mean = float(train_values.mean())
            sd = float(train_values.std(ddof=0))
            if not np.isfinite(sd) or sd <= 0.0:
                sd = 1.0
            train_scaled = ((train_values - mean) / sd).to_numpy(dtype=float).reshape(-1, 1)
            test_scaled = ((test_values - mean) / sd).to_numpy(dtype=float).reshape(-1, 1)
            transformed_train_parts.append(train_scaled)
            transformed_test_parts.append(test_scaled)
            transformed_names.append(col)
            if transformed_penalty is not None:
                transformed_penalty[col] = base_penalty
            transformed_to_original[col] = col

    x_train = np.hstack(transformed_train_parts) if transformed_train_parts else np.empty((len(train_df), 0), dtype=float)
    x_test = np.hstack(transformed_test_parts) if transformed_test_parts else np.empty((len(test_df), 0), dtype=float)
    return x_train, x_test, transformed_names, transformed_penalty, transformed_to_original


def prepare_model_inputs(
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: list[str],
    penalty_weights: dict[str, float] | None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float] | None, dict[str, str]]:
    if model_name in {"llm_ac", "ac"}:
        return preprocess_for_cox(
            train_df=train_df,
            test_df=test_df,
            feature_names=feature_names,
            penalty_weights=penalty_weights if model_name == "llm_ac" else None,
        )
    if model_name in {"rsf", "llm_rsf"}:
        x_train, x_test, transformed_names, transformed_to_original = preprocess_for_forest(
            train_df=train_df,
            test_df=test_df,
            feature_names=feature_names,
        )
        return x_train, x_test, transformed_names, None, transformed_to_original
    raise ValueError(f"Unsupported model: {model_name}")


def aggregate_feature_importance(
    model: CoxSurvivalModel,
    transformed_feature_names: list[str],
    transformed_to_original: dict[str, str],
) -> list[dict[str, float | str]]:
    raw_importance = np.asarray(model.feature_importance(), dtype=float)
    aggregate: dict[str, float] = {}
    for name, value in zip(transformed_feature_names, raw_importance, strict=False):
        original = transformed_to_original.get(name, name)
        aggregate[original] = aggregate.get(original, 0.0) + float(value)
    ranked = sorted(aggregate.items(), key=lambda x: (-x[1], x[0]))
    return [{"feature": name, "importance": float(value)} for name, value in ranked]


def fit_model_for_name(
    model_name: str,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    llm_ac_lam: float,
    ac_lam: float,
    forest_trees: int,
    seed: int,
    penalty_weights: dict[str, float] | None,
    feature_scores: dict[str, float] | None,
):
    if model_name == "llm_ac":
        return fit_weighted_adaptive_lasso_cox(
            x_train,
            time_train,
            event_train,
            feature_names,
            penalty_weights=penalty_weights or {name: 1.0 for name in feature_names},
            lam=float(llm_ac_lam),
        )
    if model_name == "ac":
        return fit_adaptive_lasso_cox(
            x_train,
            time_train,
            event_train,
            feature_names,
            lam=float(ac_lam),
        )
    if model_name == "rsf":
        return fit_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            n_estimators=int(forest_trees),
            random_state=int(seed),
        )
    if model_name == "llm_rsf":
        return fit_weighted_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_scores=feature_scores or {name: 0.0 for name in feature_names},
            n_estimators=int(forest_trees),
            random_state=int(seed),
        )
    raise ValueError(f"Unsupported model: {model_name}")


def tune_single_cox_lambda(
    model_name: str,
    train_df: pd.DataFrame,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    lam_grid: list[float],
    cv_folds: int,
    seed: int,
    penalty_weights: dict[str, float] | None,
) -> dict:
    labels = event_train.astype(int)
    class_counts = np.bincount(labels, minlength=2)
    max_folds = int(class_counts.min())
    n_splits = min(int(cv_folds), max_folds)
    if n_splits < 2:
        raise ValueError(
            f"Not enough events/censoring balance for {model_name} tuning: "
            f"class_counts={class_counts.tolist()}, requested_cv_folds={cv_folds}"
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    best_lambda = float(lam_grid[-1])
    best_score = -np.inf
    cv_scores: dict[str, float | None] = {}

    for lam in lam_grid:
        fold_scores: list[float] = []
        for train_idx, val_idx in splitter.split(train_df, labels):
            df_tr = train_df.iloc[train_idx].reset_index(drop=True)
            df_va = train_df.iloc[val_idx].reset_index(drop=True)
            t_tr, t_va = time_train[train_idx], time_train[val_idx]
            e_tr, e_va = event_train[train_idx], event_train[val_idx]
            try:
                x_tr, x_va, feature_names_tr, penalty_weights_tr, _ = prepare_model_inputs(
                    model_name=model_name,
                    train_df=df_tr,
                    test_df=df_va,
                    feature_names=feature_names,
                    penalty_weights=penalty_weights,
                )
                model = fit_model_for_name(
                    model_name=model_name,
                    x_train=x_tr,
                    time_train=t_tr,
                    event_train=e_tr,
                    feature_names=feature_names_tr,
                    llm_ac_lam=float(lam),
                    ac_lam=float(lam),
                    forest_trees=0,
                    seed=int(seed),
                    penalty_weights=penalty_weights_tr,
                    feature_scores=None,
                )
                score = cindex(e_va, t_va, model.predict_risk(x_va))
            except Exception:
                continue
            if np.isfinite(score):
                fold_scores.append(float(score))

        key = f"{float(lam):g}"
        if fold_scores:
            mean_score = float(np.mean(fold_scores))
            cv_scores[key] = mean_score
            if mean_score > best_score + 1e-12:
                best_score = mean_score
                best_lambda = float(lam)
        else:
            cv_scores[key] = None

    return {
        "model": model_name,
        "best_lambda": float(best_lambda),
        "best_cv_cindex": None if not np.isfinite(best_score) else float(best_score),
        "cv_scores": cv_scores,
        "cv_folds_used": int(n_splits),
    }


def fit_weighted_adaptive_lasso_cox(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    penalty_weights: dict[str, float],
    lam: float,
) -> CoxSurvivalModel:
    try:
        from lifelines import CoxPHFitter
        from lifelines.exceptions import ConvergenceWarning
    except ImportError as exc:  # pragma: no cover
        raise ImportError("lifelines is required. Install it with: pip install lifelines") from exc

    df = pd.DataFrame(np.asarray(x_train, dtype=float), columns=feature_names)
    df["time"] = np.asarray(time_train, dtype=float)
    df["event"] = np.asarray(event_train, dtype=bool)
    penalty_vec = np.asarray([float(penalty_weights.get(name, 1.0)) for name in feature_names], dtype=float)
    mean_penalty = float(np.mean(penalty_vec))
    if np.isfinite(mean_penalty) and mean_penalty > 0.0:
        penalty_vec = penalty_vec / mean_penalty

    model = CoxPHFitter(penalizer=float(lam) * penalty_vec, l1_ratio=1.0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            model.fit(df, duration_col="time", event_col="event", show_progress=False)
    return CoxSurvivalModel(model, feature_names, penalty_vec)


def default_run_dir(weights_json: str | None) -> Path:
    return DEFAULT_BENCHMARK_DIR


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark survival baselines for KASurv.")
    parser.add_argument("--dataset", default="ADNI", choices=VALID_DATASETS)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--models", default=None)
    parser.add_argument("--weights-json", default=None)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cox-lam", type=float, default=1)
    parser.add_argument("--llm-ac-lam", type=float, default=None)
    parser.add_argument("--ac-lam", type=float, default=None)
    parser.add_argument("--lam-grid", default="0.001,0.01,0.1,0.5,1,5,10")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--forest-trees", type=int, default=50)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--tune-only", action="store_true")
    args = parser.parse_args()

    default_data_paths = {
        "ADNI": "data/ADNI/adni_baseline_imputed.csv",
        "METABRIC": "data/METABRIC/metabric_baseline_imputed.csv",
        "NKI70": "data/NKI70/nki70_baseline.csv",
    }
    dataset = str(args.dataset).upper()
    data_path = Path(args.data_path or default_data_paths[dataset])
    work, feature_names = load_dataset_data(dataset, data_path)
    feature_df = work[feature_names].copy()
    time = work[TIME_COL].to_numpy(dtype=float)
    event = work[EVENT_COL].to_numpy(dtype=bool)
    selected_models = parse_models(args.models)
    need_custom = any(model in {"llm_ac", "llm_rsf"} for model in selected_models)

    penalty_weights: dict[str, float] | None = None
    feature_scores: dict[str, float] | None = None
    if need_custom:
        weights_path = Path(args.weights_json) if args.weights_json else Path(DEFAULT_WEIGHT_PATHS[dataset])
        if not weights_path.exists():
            raise ValueError(f"Weight file not found: {weights_path}")
        penalty_weights, feature_scores = load_custom_weights(weights_path, feature_names)
    else:
        weights_path = Path(args.weights_json) if args.weights_json else None

    llm_ac_lam = float(args.llm_ac_lam) if args.llm_ac_lam is not None else float(args.cox_lam)
    ac_lam = float(args.ac_lam) if args.ac_lam is not None else float(args.cox_lam)

    if args.tune_only:
        train_idx, _ = train_test_split(
            np.arange(len(work)),
            test_size=float(args.test_size),
            random_state=int(args.seed),
            stratify=event.astype(int),
        )
        train_idx = np.asarray(train_idx, dtype=int)
        feature_train = feature_df.iloc[train_idx].reset_index(drop=True)
        time_train = time[train_idx]
        event_train = event[train_idx]
        lam_grid = parse_float_list(args.lam_grid)
        tuned: dict[str, dict] = {}
        for model_name in selected_models:
            if model_name not in {"llm_ac", "ac"}:
                continue
            tuned[model_name] = tune_single_cox_lambda(
                model_name=model_name,
                train_df=feature_train,
                time_train=time_train,
                event_train=event_train,
                feature_names=feature_names,
                lam_grid=lam_grid,
                cv_folds=int(args.cv_folds),
                seed=int(args.seed),
                penalty_weights=penalty_weights if model_name == "llm_ac" else None,
            )

        payload = {
            "dataset": dataset,
            "data_path": str(data_path.resolve()),
            "models": selected_models,
            "weights_json": str(weights_path.resolve()) if weights_path is not None else None,
            "test_size": float(args.test_size),
            "train_fraction": float(1.0 - float(args.test_size)),
            "seed": int(args.seed),
            "lam_grid": lam_grid,
            "cv_folds": int(args.cv_folds),
            "tuned_lambdas": tuned,
        }
        if args.output_json:
            result_path = Path(args.output_json)
            result_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(str(weights_path) if weights_path else None)
            run_dir.mkdir(parents=True, exist_ok=True)
            result_path = run_dir / "benchmark_tuning.json"
        write_json(result_path, payload)
        print(f"Saved tuning results: {result_path}")
        return

    train_idx, test_idx = train_test_split(
        np.arange(len(work)),
        test_size=float(args.test_size),
        random_state=int(args.seed),
        stratify=event.astype(int),
    )
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    train_df = feature_df.iloc[train_idx].reset_index(drop=True)
    test_df = feature_df.iloc[test_idx].reset_index(drop=True)
    time_train, time_test = time[train_idx], time[test_idx]
    event_train, event_test = event[train_idx], event[test_idx]

    results: dict[str, dict[str, float | None]] = {}
    feature_importance: dict[str, list[dict[str, float | str]]] = {}
    progress = tqdm(selected_models, desc=f"Benchmark [{dataset}]", unit="model")
    for model_name in progress:
        progress.set_postfix_str(model_name)
        x_train, x_test, feature_names_model, penalty_weights_model, transformed_to_original = prepare_model_inputs(
            model_name=model_name,
            train_df=train_df,
            test_df=test_df,
            feature_names=feature_names,
            penalty_weights=penalty_weights,
        )
        if model_name == "llm_ac":
            model = fit_model_for_name(
                model_name=model_name,
                x_train=x_train,
                time_train=time_train,
                event_train=event_train,
                feature_names=feature_names_model,
                llm_ac_lam=llm_ac_lam,
                ac_lam=ac_lam,
                forest_trees=int(args.forest_trees),
                seed=int(args.seed),
                penalty_weights=penalty_weights_model,
                feature_scores=feature_scores,
            )
            results["llm_ac"] = {
                "c_index": cindex(event_test, time_test, model.predict_risk(x_test)),
                "integrated_brier_score": integrated_brier(
                    model, x_test, event_train, time_train, event_test, time_test
                ),
            }
            feature_importance["llm_ac"] = aggregate_feature_importance(
                model, feature_names_model, transformed_to_original
            )
        elif model_name == "ac":
            model = fit_model_for_name(
                model_name=model_name,
                x_train=x_train,
                time_train=time_train,
                event_train=event_train,
                feature_names=feature_names_model,
                llm_ac_lam=llm_ac_lam,
                ac_lam=ac_lam,
                forest_trees=int(args.forest_trees),
                seed=int(args.seed),
                penalty_weights=penalty_weights_model,
                feature_scores=feature_scores,
            )
            results["ac"] = {
                "c_index": cindex(event_test, time_test, model.predict_risk(x_test)),
                "integrated_brier_score": integrated_brier(
                    model, x_test, event_train, time_train, event_test, time_test
                ),
            }
            feature_importance["ac"] = aggregate_feature_importance(
                model, feature_names_model, transformed_to_original
            )
        elif model_name == "rsf":
            model = fit_model_for_name(
                model_name=model_name,
                x_train=x_train,
                time_train=time_train,
                event_train=event_train,
                feature_names=feature_names_model,
                llm_ac_lam=llm_ac_lam,
                ac_lam=ac_lam,
                forest_trees=int(args.forest_trees),
                seed=int(args.seed),
                penalty_weights=penalty_weights_model,
                feature_scores=feature_scores,
            )
            results["rsf"] = {
                "c_index": cindex(event_test, time_test, model.predict_risk(x_test)),
                "integrated_brier_score": integrated_brier(
                    model, x_test, event_train, time_train, event_test, time_test
                ),
            }
            feature_importance["rsf"] = aggregate_feature_importance(
                model, feature_names_model, transformed_to_original
            )
        elif model_name == "llm_rsf":
            model = fit_model_for_name(
                model_name=model_name,
                x_train=x_train,
                time_train=time_train,
                event_train=event_train,
                feature_names=feature_names_model,
                llm_ac_lam=llm_ac_lam,
                ac_lam=ac_lam,
                forest_trees=int(args.forest_trees),
                seed=int(args.seed),
                penalty_weights=penalty_weights_model,
                feature_scores=feature_scores,
            )
            results["llm_rsf"] = {
                "c_index": cindex(event_test, time_test, model.predict_risk(x_test)),
                "integrated_brier_score": integrated_brier(
                    model, x_test, event_train, time_train, event_test, time_test
                ),
            }
            feature_importance["llm_rsf"] = aggregate_feature_importance(
                model, feature_names_model, transformed_to_original
            )

    print("Test-set metrics")
    for name, metric_dict in results.items():
        print(
            f"  {name}: "
            f"C-index={metric_dict['c_index']:.4f}, "
            f"IBS={metric_dict['integrated_brier_score'] if metric_dict['integrated_brier_score'] is not None else 'NA'}"
        )

    if args.output_json:
        result_path = Path(args.output_json)
        result_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(str(weights_path) if weights_path else None)
        run_dir.mkdir(parents=True, exist_ok=True)
        result_path = run_dir / "benchmark_results.json"
    payload = {
        "dataset": dataset,
        "data_path": str(data_path.resolve()),
        "models": selected_models,
        "weights_json": str(weights_path.resolve()) if weights_path is not None else None,
        "seed": int(args.seed),
        "test_size": float(args.test_size),
        "cox_lam": float(args.cox_lam),
        "llm_ac_lam": float(llm_ac_lam),
        "ac_lam": float(ac_lam),
        "lam_grid": parse_float_list(args.lam_grid),
        "cv_folds": int(args.cv_folds),
        "forest_trees": int(args.forest_trees),
        "feature_names": feature_names,
        "results": results,
        "feature_importance": feature_importance,
    }
    if penalty_weights is not None:
        payload["penalty_weights"] = penalty_weights
    if feature_scores is not None:
        payload["feature_scores"] = feature_scores
    write_json(result_path, payload)
    print(f"Saved benchmark results: {result_path}")


if __name__ == "__main__":
    main()
