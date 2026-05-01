from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from kasurv.adni_subset import get_adni_model_feature_columns
from kasurv.stage4 import (
    CoxSurvivalModel,
    fit_adaptive_lasso_cox,
    fit_random_survival_forest,
    fit_slanted_random_survival_forest,
)

TIME_COL = "duration"
EVENT_COL = "event"
RESULTS_ROOT = Path("results/examples")
DEFAULT_BENCHMARK_DIR = RESULTS_ROOT / "benchmark"
VALID_MODELS = [
    "llm_lasso",
    "enriched_survival_forest",
    "adaptive_lasso",
    "survival_random_forest",
]


def load_adni_data(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(csv_path)
    feature_names = get_adni_model_feature_columns(csv_path)
    work = df[feature_names + [TIME_COL, EVENT_COL]].copy()
    for col in feature_names:
        if not pd.api.types.is_numeric_dtype(work[col]):
            work[col] = work[col].astype("category").cat.codes.astype(float)
    work = work.dropna(axis=0).reset_index(drop=True)

    x = work[feature_names].to_numpy(dtype=float)
    time = work[TIME_COL].to_numpy(dtype=float)
    event = work[EVENT_COL].to_numpy(dtype=bool)
    return x, time, event, feature_names


def cindex(event: np.ndarray, time: np.ndarray, risk: np.ndarray) -> float:
    try:
        from sksurv.metrics import concordance_index_censored
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scikit-survival is required. Install it with: pip install scikit-survival") from exc
    return float(concordance_index_censored(event.astype(bool), time.astype(float), risk.astype(float))[0])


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


def fit_llm_lasso_cox(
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
    parser = argparse.ArgumentParser(description="Benchmark ADNI baselines for KASurv.")
    parser.add_argument("--adni-path", default="data/ADNI/adni_baseline_imputed.csv")
    parser.add_argument("--models", default=None)
    parser.add_argument("--weights-json", default=None)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cox-lam", type=float, default=1)
    parser.add_argument("--forest-trees", type=int, default=50)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    x, time, event, feature_names = load_adni_data(Path(args.adni_path))
    selected_models = parse_models(args.models)
    need_custom = any(model in {"llm_lasso", "enriched_survival_forest"} for model in selected_models)

    penalty_weights: dict[str, float] | None = None
    feature_scores: dict[str, float] | None = None
    if need_custom:
        if not args.weights_json:
            raise ValueError("--weights-json is required for llm_lasso and enriched_survival_forest.")
        penalty_weights, feature_scores = load_custom_weights(Path(args.weights_json), feature_names)

    x_train, x_test, time_train, time_test, event_train, event_test = train_test_split(
        x,
        time,
        event,
        test_size=float(args.test_size),
        random_state=int(args.seed),
        stratify=event.astype(int),
    )

    results: dict[str, float] = {}
    progress = tqdm(selected_models, desc="Benchmark [ADNI]", unit="model")
    for model_name in progress:
        progress.set_postfix_str(model_name)
        if model_name == "llm_lasso":
            model = fit_llm_lasso_cox(
                x_train,
                time_train,
                event_train,
                feature_names,
                penalty_weights=penalty_weights or {name: 1.0 for name in feature_names},
                lam=float(args.cox_lam),
            )
            results["llm_lasso"] = cindex(event_test, time_test, model.predict_risk(x_test))
        elif model_name == "adaptive_lasso":
            model = fit_adaptive_lasso_cox(
                x_train,
                time_train,
                event_train,
                feature_names,
                lam=float(args.cox_lam),
            )
            results["adaptive_lasso"] = cindex(event_test, time_test, model.predict_risk(x_test))
        elif model_name == "survival_random_forest":
            model = fit_random_survival_forest(
                x_train,
                time_train,
                event_train,
                feature_names,
                n_estimators=int(args.forest_trees),
                random_state=int(args.seed),
            )
            results["survival_random_forest"] = cindex(event_test, time_test, model.predict_risk(x_test))
        elif model_name == "enriched_survival_forest":
            model = fit_slanted_random_survival_forest(
                x_train,
                time_train,
                event_train,
                feature_names,
                feature_scores=feature_scores or {name: 0.0 for name in feature_names},
                n_estimators=int(args.forest_trees),
                random_state=int(args.seed),
            )
            results["enriched_survival_forest"] = cindex(event_test, time_test, model.predict_risk(x_test))

    print("Test-set C-index")
    for name, value in results.items():
        print(f"  {name}: {value:.4f}")

    if args.output_json:
        result_path = Path(args.output_json)
        result_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(args.weights_json)
        run_dir.mkdir(parents=True, exist_ok=True)
        result_path = run_dir / "benchmark_results.json"
    payload = {
        "dataset": "ADNI",
        "adni_path": str(Path(args.adni_path).resolve()),
        "models": selected_models,
        "weights_json": str(Path(args.weights_json).resolve()) if args.weights_json else None,
        "seed": int(args.seed),
        "test_size": float(args.test_size),
        "cox_lam": float(args.cox_lam),
        "forest_trees": int(args.forest_trees),
        "feature_names": feature_names,
        "results": results,
    }
    if penalty_weights is not None:
        payload["penalty_weights"] = penalty_weights
    if feature_scores is not None:
        payload["feature_scores"] = feature_scores
    write_json(result_path, payload)
    print(f"Saved benchmark results: {result_path}")


if __name__ == "__main__":
    main()
