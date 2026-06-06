from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm.auto import tqdm

from kasurv.dataset_registry import default_data_path
from kasurv.dataset_registry import model_feature_columns
from kasurv.dataset_registry import stage1_dataset
from kasurv.shared_splits import get_or_create_split_indices
from kasurv.stage2 import LLMClient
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
DEFAULT_MODELS = [
    "rsf",
    "enriched_rsf",
    "llm_score",
    "llm_rank",
    "lmpriors",
]
VALID_MODELS = [
    "enriched_rsf",
    "llm_score",
    "llm_rank",
    "lmpriors",
    "llm_ac",
    "llm_rsf",
    "ac",
    "rsf",
    "coxph",
]
VALID_DATASETS = ["ADNI", "METABRIC", "NKI70", "TCGA", "SUPPORT", "RHC"]
NON_FEATURE_COLUMNS_BY_DATASET = {
    "ADNI": {"PTID"},
    "METABRIC": set(),
    "NKI70": set(),
    "TCGA": set(),
    "SUPPORT": set(),
    "RHC": set(),
}
DEFAULT_WEIGHT_PATHS = {
    "ADNI": "data/ADNI/direct_weights_from_llm.json",
    "METABRIC": "data/METABRIC/direct_weights_from_llm_reduced.json",
    "NKI70": "data/NKI70/direct_weights_from_llm.json",
    "SUPPORT": "data/SUPPORT/direct_weights_from_llm.json",
    "RHC": "data/RHC/direct_weights_from_llm.json",
}
DEFAULT_TEST_SIZES = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95"
DEFAULT_N_REPS = 50
DEFAULT_BASE_SEED = 2026
DEFAULT_TUNE_SEED = 4242
SHARED_SPLIT_ROOT = RESULTS_ROOT / "shared_splits"
LLM_PRIOR_CACHE_DIRNAME = "llm_priors"
MODEL_COMPARISON_BASELINES = {
    "enriched_rsf": ["rsf"],
    "llm_score": ["rsf"],
    "llm_rank": ["rsf"],
    "lmpriors": ["rsf"],
    "llm_ac": ["coxph", "ac"],
    "llm_rsf": ["rsf"],
}
MODEL_DISPLAY = {
    "enriched_rsf": "Enriched RSF (Amaratunga)",
    "llm_score": "LLM-Score",
    "llm_rank": "LLM-Rank",
    "lmpriors": "LMPriors",
    "llm_ac": "Direct-Weight LLM Adaptive Cox",
    "llm_rsf": "Direct-Weight LLM RSF",
    "ac": "Adaptive Lasso Cox",
    "rsf": "Random Survival Forest",
    "coxph": "Cox PH",
}
FOREST_MODELS = {
    "rsf",
    "llm_rsf",
    "enriched_rsf",
    "llm_score",
    "llm_rank",
    "lmpriors",
}
COX_MODELS = {"llm_ac", "ac", "coxph"}
FEATURE_SCORE_MODELS = {
    "llm_rsf",
    "enriched_rsf",
}
SELECTOR_MODELS = {"llm_score", "llm_rank", "lmpriors"}
DIRECT_WEIGHT_MODELS = {"llm_ac", "llm_rsf"}


def load_dataset_data(dataset: str, csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    dataset = dataset.upper()
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    df = pd.read_csv(csv_path, low_memory=False)
    feature_names = model_feature_columns(dataset, csv_path)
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

    train_time = np.asarray(time_train, dtype=float)
    train_event = np.asarray(event_train, dtype=bool)
    test_time = np.asarray(time_test, dtype=float)
    test_event = np.asarray(event_test, dtype=bool)

    train_event_times = np.sort(np.unique(train_time[train_event]))
    if train_event_times.size < 2:
        return None

    test_min = float(np.min(test_time))
    test_max = float(np.max(test_time))
    if not np.isfinite(test_min) or not np.isfinite(test_max) or test_max <= test_min:
        return None

    lower = float(max(train_event_times.min(), test_min))
    upper = float(min(train_event_times.max(), np.nextafter(test_max, -np.inf)))

    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        return None

    times = np.linspace(lower, upper, int(n_times))
    surv_pred = model.predict_survival(x_test, times)
    y_train = Surv.from_arrays(event=train_event, time=train_time)
    y_test = Surv.from_arrays(event=test_event, time=test_time)
    try:
        return float(integrated_brier_score(y_train, y_test, surv_pred, times))
    except ValueError:
        return None


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_models(value: str | None) -> list[str]:
    if not value:
        return list(DEFAULT_MODELS)
    items = [item.strip() for item in value.split(",") if item.strip()]
    invalid = sorted(set(items) - set(VALID_MODELS))
    if invalid:
        raise ValueError(f"Unknown model names: {', '.join(invalid)}")
    return items


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def slugify(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value)).strip("_")


def rank_normalize_feature_scores(feature_scores: dict[str, float] | None, feature_names: list[str]) -> dict[str, float]:
    if not feature_scores:
        return {name: 0.0 for name in feature_names}
    ordered = sorted(
        ((name, float(feature_scores.get(name, 0.0))) for name in feature_names),
        key=lambda item: (-item[1], item[0]),
    )
    n = len(ordered)
    if n <= 1:
        return {name: 1.0 for name, _ in ordered} if ordered else {}
    out: dict[str, float] = {}
    for idx, (name, _) in enumerate(ordered):
        out[name] = float((n - idx - 1) / (n - 1))
    return out


def feature_scores_for_model(
    model_name: str,
    feature_scores: dict[str, float] | None,
    feature_names: list[str],
) -> dict[str, float] | None:
    if model_name not in FEATURE_SCORE_MODELS:
        return None
    base_scores = {name: float((feature_scores or {}).get(name, 0.0)) for name in feature_names}
    return base_scores


def selector_model_name(model_name: str) -> str | None:
    if model_name in {"llm_score", "llm_rank", "lmpriors"}:
        return model_name
    return None


def benchmark_feature_metadata(dataset: str, data_path: Path, feature_names: list[str]) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    cfg = stage1_dataset(dataset, data_path)
    features = dict(cfg.get("features", {}) or {})
    outcome = dict(cfg.get("outcome", {}) or {})
    ordered: dict[str, dict[str, object]] = {}
    for name in feature_names:
        meta = dict(features.get(name, {}) or {})
        ordered[name] = {
            "key": name,
            "label": str(meta.get("name") or name),
            "definition": str(meta.get("definition") or ""),
            "aliases": list(meta.get("aliases", []) or []),
        }
    return ordered, outcome


def llm_prior_cache_path(run_root: Path, dataset: str, provider: str, model: str, prior_name: str) -> Path:
    return run_root / dataset.lower() / LLM_PRIOR_CACHE_DIRNAME / f"{prior_name}_{provider}_{slugify(model)}.json"


def selector_k(feature_names: list[str], selector_frac: float) -> int:
    n_features = len(feature_names)
    return max(1, min(n_features, int(np.ceil(float(selector_frac) * n_features))))


def score_prompt(dataset: str, outcome: dict[str, object], feature_meta: dict[str, dict[str, object]]) -> str:
    feature_block = "\n".join(f"- {feature_key}" for feature_key in feature_meta.keys())
    return f"""
You are scoring the marginal biomedical relevance of all features for a survival prediction task.

Dataset: {dataset}
Outcome:
- name: {outcome.get('name')}
- definition: {outcome.get('definition')}

Features:
{feature_block}

Return valid JSON with this schema:
{{
  "scores": {{
    "feature_key_1": <number between 0 and 1>,
    "feature_key_2": <number between 0 and 1>
  }},
  "confidence": {{
    "feature_key_1": <number between 0 and 1>,
    "feature_key_2": <number between 0 and 1>
  }},
  "reasons": {{
    "feature_key_1": "<short reason>",
    "feature_key_2": "<short reason>"
  }}
}}

Interpretation:
- 1.0 means the feature is very relevant to predicting the outcome.
- 0.0 means the feature is minimally relevant.

Rules:
- Include every provided feature key exactly once in the `scores` object.
- Use the provided feature keys verbatim.
- Base the judgment on the feature names and the outcome only.
- Do not assume any extra feature metadata beyond the provided keys.

Do not include markdown or extra text.
""".strip()


def rank_prompt(dataset: str, outcome: dict[str, object], feature_meta: dict[str, dict[str, object]]) -> str:
    feature_block = "\n".join(f"- {feature_key}" for feature_key in feature_meta.keys())
    return f"""
You are ranking biomedical features for relevance to a survival prediction task.

Dataset: {dataset}
Outcome:
- name: {outcome.get('name')}
- definition: {outcome.get('definition')}

Features:
{feature_block}

Return valid JSON with this schema:
{{
  "ranking": ["feature_key_1", "feature_key_2", "...", "feature_key_d"],
  "reason_top": "<brief summary of why the top features rank highly>"
}}

Rules:
- Use each feature key exactly once.
- The first feature should be the most relevant to the outcome.
- The last feature should be the least relevant.
- Do not include keys not in the provided list.
- Base the ranking on the feature names and the outcome only.
- Do not assume any extra feature metadata beyond the provided keys.
""".strip()


def lmpriors_prompt(dataset: str, outcome: dict[str, object], feature_key: str, meta: dict[str, object]) -> str:
    aliases = list(meta.get("aliases", []) or [])
    alias_text = ", ".join(map(str, aliases[:6])) if aliases else "None"
    return f"""
You are judging whether a biomedical feature is relevant for a survival prediction task.

Dataset: {dataset}
Outcome:
- name: {outcome.get('name')}
- definition: {outcome.get('definition')}

Feature:
- key: {feature_key}
- label: {meta.get('label')}
- definition: {meta.get('definition')}
- aliases: {alias_text}

Answer with exactly one character:
- `T` if the feature is relevant for predicting the outcome.
- `F` if the feature is not relevant for predicting the outcome.

Do not include any other text.
""".strip()


def compute_llm_score_prior(
    *,
    dataset: str,
    feature_names: list[str],
    feature_meta: dict[str, dict[str, object]],
    outcome: dict[str, object],
    provider: str,
    model: str,
) -> dict[str, object]:
    print(f"Preparing LLM-Score prior for {dataset}: scoring {len(feature_names)} features with {provider}/{model}")
    client = LLMClient(provider, model)
    response = client.json_response(score_prompt(dataset, outcome, feature_meta))
    raw_scores = dict(response.get("scores", {}) or {})
    raw_confidence = dict(response.get("confidence", {}) or {})
    raw_reasons = dict(response.get("reasons", {}) or {})
    scores = {feature_key: float(np.clip(float(raw_scores.get(feature_key, 0.0)), 0.0, 1.0)) for feature_key in feature_names}
    confidence = {
        feature_key: float(np.clip(float(raw_confidence.get(feature_key, 0.0)), 0.0, 1.0))
        for feature_key in feature_names
    }
    reasons = {feature_key: str(raw_reasons.get(feature_key, "")) for feature_key in feature_names}
    return {
        "method": "llm_score",
        "scores": scores,
        "confidence": confidence,
        "reasons": reasons,
    }


def compute_llm_rank_prior(
    *,
    dataset: str,
    feature_names: list[str],
    feature_meta: dict[str, dict[str, object]],
    outcome: dict[str, object],
    provider: str,
    model: str,
) -> dict[str, object]:
    print(f"Preparing LLM-Rank prior for {dataset}: ranking {len(feature_names)} features with {provider}/{model}")
    client = LLMClient(provider, model)
    response = client.json_response(rank_prompt(dataset, outcome, feature_meta))
    raw_ranking = [str(item) for item in list(response.get("ranking", []) or [])]
    ranking = [name for name in raw_ranking if name in set(feature_names)]
    missing = [name for name in feature_names if name not in ranking]
    ranking.extend(sorted(missing))
    n = len(ranking)
    scores = {
        name: float((n - idx - 1) / (n - 1)) if n > 1 else 1.0
        for idx, name in enumerate(ranking)
    }
    return {
        "method": "llm_rank",
        "ranking": ranking,
        "scores": scores,
        "reason_top": str(response.get("reason_top", "")),
    }


def compute_lmpriors_prior(
    *,
    dataset: str,
    feature_names: list[str],
    feature_meta: dict[str, dict[str, object]],
    outcome: dict[str, object],
    provider: str,
    model: str,
    threshold: float,
) -> dict[str, object]:
    if provider != "openai":
        raise ValueError("LMPriors currently requires provider='openai' because it depends on token logprobs.")
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for LMPriors.")

    client = OpenAI(api_key=api_key)
    scores: dict[str, float] = {}
    decisions: dict[str, bool] = {}
    tokens: dict[str, str] = {}
    token_logprobs: dict[str, float] = {}
    logprob_true: dict[str, float] = {}
    logprob_false: dict[str, float] = {}
    criterion_scores: dict[str, float] = {}
    print(
        f"Preparing LMPriors for {dataset}: evaluating {len(feature_names)} features with {provider}/{model}, "
        f"threshold={float(threshold):.3f}"
    )
    for feature_key in tqdm(feature_names, desc=f"LMPriors [{dataset}]", unit="feature"):
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Complete the user prompt, output only 'T' or 'F'."},
                {"role": "user", "content": lmpriors_prompt(dataset, outcome, feature_key, feature_meta[feature_key])},
            ],
            max_completion_tokens=16,
            logprobs=True,
            top_logprobs=5,
            temperature=0,
        )
        content_items = list(response.choices[0].logprobs.content or [])
        token_info = None
        for item in content_items:
            stripped = str(item.token).strip()
            if stripped in {"T", "F"}:
                token_info = item
                break
        if token_info is None and content_items:
            token_info = content_items[0]
        if token_info is None:
            raise ValueError(f"No token logprobs returned for feature {feature_key}")

        generated_token = str(token_info.token).strip()
        top = list(getattr(token_info, "top_logprobs", []) or [])
        top_map = {str(entry.token).strip(): float(entry.logprob) for entry in top if str(entry.token).strip()}
        chosen_logprob = float(token_info.logprob)
        if generated_token:
            top_map[generated_token] = chosen_logprob
        lp_true = float(top_map.get("T", -9999.0))
        lp_false = float(top_map.get("F", -9999.0))
        criterion = float(lp_true - lp_false)
        sigmoid_score = float(1.0 / (1.0 + np.exp(-np.clip(criterion, -50.0, 50.0))))
        decisions[feature_key] = bool(criterion >= float(threshold))
        scores[feature_key] = sigmoid_score
        tokens[feature_key] = generated_token
        token_logprobs[feature_key] = chosen_logprob
        logprob_true[feature_key] = lp_true
        logprob_false[feature_key] = lp_false
        criterion_scores[feature_key] = criterion
    return {
        "method": "lmpriors",
        "scores": scores,
        "decisions": decisions,
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "logprob_true": logprob_true,
        "logprob_false": logprob_false,
        "criterion_scores": criterion_scores,
        "threshold": float(threshold),
    }


def load_or_compute_llm_prior(
    *,
    prior_name: str,
    run_root: Path,
    dataset: str,
    data_path: Path,
    feature_names: list[str],
    provider: str,
    model: str,
    force_recompute: bool = False,
    lmpriors_threshold: float = 0.2,
) -> dict[str, object]:
    cache_path = llm_prior_cache_path(run_root, dataset, provider, model, prior_name)
    if cache_path.exists() and not force_recompute:
        cached = json.loads(cache_path.read_text())
        if prior_name != "lmpriors" or float(cached.get("threshold", lmpriors_threshold)) == float(lmpriors_threshold):
            print(f"Using cached {prior_name} prior for {dataset}: {cache_path}")
            return cached
    print(f"Computing {prior_name} prior for {dataset} and saving to: {cache_path}")
    feature_meta, outcome = benchmark_feature_metadata(dataset, data_path, feature_names)
    if prior_name == "llm_score":
        payload = compute_llm_score_prior(
            dataset=dataset,
            feature_names=feature_names,
            feature_meta=feature_meta,
            outcome=outcome,
            provider=provider,
            model=model,
        )
    elif prior_name == "llm_rank":
        payload = compute_llm_rank_prior(
            dataset=dataset,
            feature_names=feature_names,
            feature_meta=feature_meta,
            outcome=outcome,
            provider=provider,
            model=model,
        )
    elif prior_name == "lmpriors":
        payload = compute_lmpriors_prior(
            dataset=dataset,
            feature_names=feature_names,
            feature_meta=feature_meta,
            outcome=outcome,
            provider=provider,
            model=model,
            threshold=float(lmpriors_threshold),
        )
    else:
        raise ValueError(f"Unsupported prior name: {prior_name}")
    payload.update(
        {
            "dataset": dataset,
            "provider": provider,
            "model": model,
            "feature_names": list(feature_names),
            "data_path": str(data_path.resolve()),
        }
    )
    write_json(cache_path, payload)
    print(f"Saved {prior_name} prior for {dataset}: {cache_path}")
    return payload


def model_backbone_metadata(model_name: str, *, error: str | None = None) -> dict[str, object]:
    status = "implemented"
    if error is not None:
        status = "error"
    payload: dict[str, object] = {
        "family": "forest" if model_name in FOREST_MODELS else "cox",
        "status": status,
    }
    if error is not None:
        payload["error"] = error
    return payload


def selected_features_for_model(
    model_name: str,
    feature_names: list[str],
    llm_prior_payloads: dict[str, dict[str, object]] | None,
    selector_frac: float,
    lmpriors_threshold: float,
) -> list[str]:
    prior_name = selector_model_name(model_name)
    if prior_name is None:
        return list(feature_names)
    payload = dict((llm_prior_payloads or {}).get(prior_name, {}) or {})
    score_map = {name: float((payload.get("scores", {}) or {}).get(name, 0.0)) for name in feature_names}
    if model_name == "lmpriors":
        criterion_scores = {name: float((payload.get("criterion_scores", {}) or {}).get(name, -9999.0)) for name in feature_names}
        ordered = sorted(feature_names, key=lambda name: (-criterion_scores.get(name, -9999.0), name))
        selected = [name for name in ordered if criterion_scores.get(name, -9999.0) >= float(lmpriors_threshold)]
        if selected:
            return selected
        return ordered[:1]
    k = selector_k(feature_names, selector_frac)
    ordered = sorted(feature_names, key=lambda name: (-score_map.get(name, 0.0), name))
    return ordered[:k]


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


def normalize_positive_scores(values: dict[str, float], feature_names: list[str]) -> dict[str, float]:
    cleaned = {name: max(0.0, float(values.get(name, 0.0))) for name in feature_names}
    max_value = max(cleaned.values(), default=0.0)
    if max_value <= 0.0:
        return {name: 0.0 for name in feature_names}
    return {name: float(cleaned[name] / max_value) for name in feature_names}


def _bh_monotone_qvalues(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    n = int(p_values.shape[0])
    if n == 0:
        return np.asarray([], dtype=float)
    order = np.argsort(p_values, kind="mergesort")
    ranked = p_values[order]
    q_ranked = np.ones(n, dtype=float)
    running = 1.0
    for rev_idx in range(n - 1, -1, -1):
        rank = rev_idx + 1
        candidate = min(float(n) / float(rank) * float(ranked[rev_idx]), 1.0)
        running = min(running, candidate)
        q_ranked[rev_idx] = running
    q_values = np.ones(n, dtype=float)
    q_values[order] = q_ranked
    return q_values


def _looks_like_categorical_encoded(values: np.ndarray) -> bool:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return False
    unique = np.unique(finite)
    if unique.size <= 1:
        return False
    if unique.size > 10:
        return False
    return bool(np.all(np.isclose(unique, np.round(unique), atol=1e-8)))


def logrank_p_value_for_feature(
    values: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    *,
    max_categorical_levels: int = 12,
) -> float:
    try:
        from scipy.stats import chi2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scipy is required. Install it with: pip install scipy") from exc

    values_arr = np.asarray(values, dtype=float)
    time_arr = np.asarray(time, dtype=float)
    event_arr = np.asarray(event, dtype=bool)
    mask = np.isfinite(values_arr) & np.isfinite(time_arr)
    values_arr = values_arr[mask]
    time_arr = time_arr[mask]
    event_arr = event_arr[mask]
    if values_arr.size < 4 or np.count_nonzero(event_arr) == 0 or np.unique(values_arr).size <= 1:
        return 1.0

    unique_values = np.unique(values_arr)
    if unique_values.size <= max_categorical_levels and np.allclose(unique_values, np.round(unique_values), atol=1e-8):
        groups = values_arr.astype(int)
    else:
        median = float(np.nanmedian(values_arr))
        groups = (values_arr > median).astype(int)
    group_values = np.unique(groups)
    if group_values.size <= 1:
        return 1.0

    observed_minus_expected = np.zeros(group_values.size, dtype=float)
    covariance = np.zeros((group_values.size, group_values.size), dtype=float)
    for event_time in np.sort(np.unique(time_arr[event_arr])):
        at_risk = time_arr >= event_time
        events_at_time = (time_arr == event_time) & event_arr
        n_total = float(np.count_nonzero(at_risk))
        d_total = float(np.count_nonzero(events_at_time))
        if n_total <= 1.0 or d_total <= 0.0:
            continue
        n_group = np.asarray([np.count_nonzero(at_risk & (groups == group)) for group in group_values], dtype=float)
        d_group = np.asarray([np.count_nonzero(events_at_time & (groups == group)) for group in group_values], dtype=float)
        expected = d_total * n_group / n_total
        observed_minus_expected += d_group - expected
        proportions = n_group / n_total
        covariance += (d_total * (n_total - d_total) / (n_total - 1.0)) * (
            np.diag(proportions) - np.outer(proportions, proportions)
        )

    if group_values.size == 2:
        variance = float(covariance[0, 0])
        if variance <= 1e-12:
            return 1.0
        statistic = float((observed_minus_expected[0] ** 2) / variance)
        df = 1
    else:
        reduced_cov = covariance[:-1, :-1]
        statistic = float(observed_minus_expected[:-1].T @ np.linalg.pinv(reduced_cov) @ observed_minus_expected[:-1])
        df = int(group_values.size - 1)
    if not np.isfinite(statistic) or statistic < 0.0:
        return 1.0
    return float(np.clip(chi2.sf(statistic, df), 1e-300, 1.0))


def compute_enriched_rsf_qvalue_weights_from_matrix(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    x_train = np.asarray(x_train, dtype=float)
    times = np.asarray(time_train, dtype=float)
    labels = np.asarray(event_train, dtype=int)
    n_features = x_train.shape[1]
    if len(np.unique(labels)) < 2 or n_features == 0:
        return {name: 0.0 for name in feature_names}

    p_values = np.ones(n_features, dtype=float)
    for idx, feature_name in enumerate(feature_names):
        values = np.asarray(x_train[:, idx], dtype=float)
        finite_mask = np.isfinite(values)
        values = values[finite_mask]
        local_labels = labels[finite_mask]
        if values.size == 0 or len(np.unique(local_labels)) < 2 or np.unique(values).size <= 1:
            p_values[idx] = 1.0
            continue
        try:
            p_value = logrank_p_value_for_feature(values, times[finite_mask], local_labels)
        except Exception:
            p_value = 1.0
        if not np.isfinite(p_value):
            p_value = 1.0
        p_values[idx] = float(np.clip(p_value, 1e-300, 1.0))

    q_values = _bh_monotone_qvalues(p_values)
    raw_weights = (1.0 / np.clip(q_values, 1e-300, 1.0)) - 1.0
    raw_weights = np.where(np.isfinite(raw_weights) & (raw_weights > 0.0), raw_weights, 0.0)
    return {name: float(raw_weights[idx]) for idx, name in enumerate(feature_names)}


def compute_enriched_rsf_feature_scores(
    train_df: pd.DataFrame,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    x_train, _, transformed_names, _ = preprocess_for_forest(train_df, train_df.iloc[:0].copy(), feature_names)
    raw_weights = compute_enriched_rsf_qvalue_weights_from_matrix(
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        feature_names=transformed_names,
    )
    return normalize_positive_scores(raw_weights, transformed_names)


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
    if model_name in COX_MODELS:
        return preprocess_for_cox(
            train_df=train_df,
            test_df=test_df,
            feature_names=feature_names,
            penalty_weights=penalty_weights if model_name == "llm_ac" else None,
        )
    if model_name in FOREST_MODELS:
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
    if model_name == "coxph":
        return fit_plain_coxph(
            x_train,
            time_train,
            event_train,
            feature_names,
        )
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
    if model_name in SELECTOR_MODELS:
        return fit_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            n_estimators=int(forest_trees),
            random_state=int(seed),
        )
    if model_name == "enriched_rsf":
        return fit_weighted_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_scores=None,
            per_tree_feature_scores_fn=compute_enriched_rsf_qvalue_weights_from_matrix,
            epsilon=0.0,
            n_estimators=int(forest_trees),
            random_state=int(seed),
        )
    if model_name in FEATURE_SCORE_MODELS:
        model_feature_scores = feature_scores_for_model(model_name, feature_scores, feature_names)
        return fit_weighted_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_scores=model_feature_scores or {name: 0.0 for name in feature_names},
            n_estimators=int(forest_trees),
            random_state=int(seed),
        )
    raise ValueError(f"Unsupported model: {model_name}")


def benchmark_feature_scores_for_model(
    model_name: str,
    *,
    train_df: pd.DataFrame,
    event_train: np.ndarray,
    feature_names: list[str],
    direct_feature_scores: dict[str, float] | None,
) -> dict[str, float] | None:
    if model_name == "enriched_rsf":
        return None
    if model_name in FEATURE_SCORE_MODELS:
        return {name: float((direct_feature_scores or {}).get(name, 0.0)) for name in feature_names}
    return None


def fit_plain_coxph(
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
) -> CoxSurvivalModel:
    try:
        from lifelines import CoxPHFitter
        from lifelines.exceptions import ConvergenceWarning
    except ImportError as exc:  # pragma: no cover
        raise ImportError("lifelines is required. Install it with: pip install lifelines") from exc

    import warnings

    df = pd.DataFrame(np.asarray(x_train, dtype=float), columns=feature_names)
    df["time"] = np.asarray(time_train, dtype=float)
    df["event"] = np.asarray(event_train, dtype=bool)
    model = CoxPHFitter(penalizer=0.0, l1_ratio=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            model.fit(df, duration_col="time", event_col="event", show_progress=False)
    return CoxSurvivalModel(model, feature_names, np.zeros(len(feature_names), dtype=float))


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


def merge_unique_strings(existing: list[str] | None, new_items: list[str] | None) -> list[str]:
    merged: list[str] = []
    for item in list(existing or []) + list(new_items or []):
        if item not in merged:
            merged.append(item)
    return merged


def sorted_unique_floats(existing: list[float] | None, new_items: list[float] | None) -> list[float]:
    merged = {float(x) for x in list(existing or []) + list(new_items or [])}
    return sorted(merged)


def run_full_eval(args: argparse.Namespace) -> None:
    datasets = parse_datasets(args.datasets if args.datasets is not None else args.dataset)
    run_root = Path(args.run_dir) if args.run_dir else DEFAULT_BENCHMARK_DIR
    run_root.mkdir(parents=True, exist_ok=True)
    selected_models = parse_models(args.models)
    test_sizes = parse_float_list(args.test_sizes)
    lam_grid = parse_float_list(args.lam_grid)
    final_summary: dict[str, object] = {}
    final_compact: dict[str, object] = {}

    for dataset in datasets:
        data_path = Path(args.data_path or default_data_path(dataset))
        work, feature_names = load_dataset_data(dataset, data_path)
        feature_df = work[feature_names].copy()
        time = work[TIME_COL].to_numpy(dtype=float)
        event = work[EVENT_COL].to_numpy(dtype=bool)
        need_custom = any(model in DIRECT_WEIGHT_MODELS for model in selected_models)
        penalty_weights = None
        feature_scores = None
        weights_path = None
        if need_custom:
            weights_path = Path(args.weights_json) if args.weights_json else Path(DEFAULT_WEIGHT_PATHS[dataset])
            if not weights_path.exists():
                raise ValueError(f"Weight file not found: {weights_path}")
            penalty_weights, feature_scores = load_custom_weights(weights_path, feature_names)

        selector_models = sorted({name for name in selected_models if selector_model_name(name) is not None})
        llm_prior_payloads: dict[str, dict[str, object]] = {}
        for model_name in selector_models:
            prior_name = selector_model_name(model_name)
            if prior_name is None:
                continue
            llm_prior_payloads[prior_name] = load_or_compute_llm_prior(
                prior_name=prior_name,
                run_root=run_root,
                dataset=dataset,
                data_path=data_path,
                feature_names=feature_names,
                provider=args.provider,
                model=args.model,
                force_recompute=bool(args.force_llm_priors),
                lmpriors_threshold=float(args.lmpriors_threshold),
            )

        dataset_dir = run_root / dataset.lower()
        dataset_summary_path = dataset_dir / "dataset_summary.json"
        existing_dataset_summary = (
            json.loads(dataset_summary_path.read_text()) if dataset_summary_path.exists() else {}
        )

        dataset_summary: dict[str, object] = {
            "dataset": dataset,
            "data_path": str(data_path.resolve()),
            "weights_json": str(weights_path.resolve()) if weights_path is not None else None,
            "llm_prior_models": merge_unique_strings(existing_dataset_summary.get("llm_prior_models"), selector_models),
            "provider": args.provider,
            "model": args.model,
            "selector_frac": float(args.selector_frac),
            "lmpriors_threshold": float(args.lmpriors_threshold),
            "models": merge_unique_strings(existing_dataset_summary.get("models"), selected_models),
            "test_sizes": sorted_unique_floats(existing_dataset_summary.get("test_sizes"), test_sizes),
            "p_fractions": sorted_unique_floats(existing_dataset_summary.get("p_fractions"), [1.0]),
            "n_reps": int(args.n_reps),
            "base_seed": int(args.base_seed),
            "tune_seed": int(args.tune_seed),
            "lam_grid": lam_grid,
            "cv_folds": int(args.cv_folds),
            "forest_trees": int(args.forest_trees),
            "settings": dict(existing_dataset_summary.get("settings") or {}),
        }
        dataset_summary["settings"].setdefault("p_1.00", {})

        existing_compact_dataset = {}
        compact_dataset: dict[str, object] = {"p_1.00": {}}
        compact_path_existing = run_root / "final_summary_M0_vs_Mstar_compact.json"
        if compact_path_existing.exists():
            existing_compact_root = json.loads(compact_path_existing.read_text())
            existing_compact_dataset = dict(existing_compact_root.get(dataset) or {})
            compact_dataset = dict(existing_compact_dataset) if existing_compact_dataset else {"p_1.00": {}}
            compact_dataset.setdefault("p_1.00", {})

        for test_size in test_sizes:
            t_key = f"test_size_{test_size_label(test_size)}"
            print(f"\n=== {dataset} benchmark: tuning for p=1.00, test_size={test_size_label(test_size)} ===")
            tuning_result = load_or_tune_setting(
                dataset_dir=dataset_dir,
                dataset=dataset,
                feature_df=feature_df,
                time=time,
                event=event,
                feature_names=feature_names,
                test_size=float(test_size),
                tune_seed=int(args.tune_seed),
                lam_grid=lam_grid,
                cv_folds=int(args.cv_folds),
                selected_models=selected_models,
                penalty_weights=penalty_weights,
                force_tuning=args.force_tuning,
            )

            replications: list[dict[str, object]] = []
            for rep in range(int(args.n_reps)):
                seed = int(args.base_seed) + rep
                print(f"=== {dataset} benchmark: replicate {rep + 1}/{int(args.n_reps)} for p=1.00, test_size={test_size_label(test_size)} ===")
                rep_path = dataset_dir / "replications" / "p_1.00" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json"
                existing_rep_payload = load_existing_replication(rep_path)
                rep_payload = None if args.force_replications else existing_rep_payload
                if rep_payload is None or any(name not in (rep_payload.get("models") or {}) for name in selected_models):
                    rep_payload = run_single_replication(
                        dataset=dataset,
                        dataset_dir=dataset_dir,
                        feature_df=feature_df,
                        time=time,
                        event=event,
                        feature_names=feature_names,
                        tuning_result=tuning_result,
                        rep=rep,
                        seed=seed,
                        forest_trees=int(args.forest_trees),
                        penalty_weights=penalty_weights,
                        feature_scores=feature_scores,
                        llm_prior_payloads=llm_prior_payloads,
                        selector_frac=float(args.selector_frac),
                        lmpriors_threshold=float(args.lmpriors_threshold),
                        existing_payload=existing_rep_payload,
                    )
                replications.append(rep_payload)

            setting_summary = {
                "tuning": tuning_result,
                "replication_summary": summarize_replications(replications),
                "replication_paths": [
                    str((dataset_dir / "replications" / "p_1.00" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json").resolve())
                    for rep in range(int(args.n_reps))
                ],
            }
            dataset_summary["settings"]["p_1.00"][t_key] = setting_summary
            compact_dataset["p_1.00"][t_key] = {
                "tuned_models": tuning_result["tuned_models"],
                "replication_summary": setting_summary["replication_summary"],
            }

        write_json(dataset_summary_path, dataset_summary)
        final_summary[dataset] = dataset_summary
        final_compact[dataset] = compact_dataset

    summary_path = run_root / "final_summary_M0_vs_Mstar.json"
    compact_path = run_root / "final_summary_M0_vs_Mstar_compact.json"
    if summary_path.exists():
        existing_final_summary = json.loads(summary_path.read_text())
        existing_final_summary.update(final_summary)
        final_summary = existing_final_summary
    if compact_path.exists():
        existing_final_compact = json.loads(compact_path.read_text())
        existing_final_compact.update(final_compact)
        final_compact = existing_final_compact
    write_json(summary_path, final_summary)
    write_json(compact_path, final_compact)
    print(f"\nSaved merged benchmark summary: {summary_path}")
    print(f"Saved compact benchmark summary: {compact_path}")


def parse_datasets(value: str | None) -> list[str]:
    if not value:
        return list(VALID_DATASETS)
    items = [item.strip().upper() for item in value.split(",") if item.strip()]
    invalid = sorted(set(items) - set(VALID_DATASETS))
    if invalid:
        raise ValueError(f"Unknown dataset names: {', '.join(invalid)}")
    return items


def p_fraction_label(p_fraction: float) -> str:
    return f"{float(p_fraction):.2f}"


def test_size_label(test_size: float) -> str:
    return f"{float(test_size):.2f}".rstrip("0").rstrip(".")


def mean_std(values: list[float | None]) -> dict[str, float | None]:
    kept = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not kept:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(kept)),
        "std": float(np.std(kept, ddof=0)),
        "n": int(len(kept)),
    }


def tune_model_spec(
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
    if model_name in {"llm_ac", "ac"}:
        return tune_single_cox_lambda(
            model_name=model_name,
            train_df=train_df,
            time_train=time_train,
            event_train=event_train,
            feature_names=feature_names,
            lam_grid=lam_grid,
            cv_folds=cv_folds,
            seed=seed,
            penalty_weights=penalty_weights if model_name == "llm_ac" else None,
        )
    return {
        "model": model_name,
        "best_lambda": None,
        "best_cv_cindex": None,
        "cv_scores": None,
        "cv_folds_used": None,
    }


def normalize_tuning_result(payload: dict[str, object]) -> dict[str, object]:
    if "tuned_models" in payload:
        return payload
    tuned_models = dict(payload.get("tuned_lambdas", {}) or {})
    normalized = dict(payload)
    normalized["tuned_models"] = tuned_models
    return normalized


def load_or_tune_setting(
    *,
    dataset_dir: Path,
    dataset: str,
    feature_df: pd.DataFrame,
    time: np.ndarray,
    event: np.ndarray,
    feature_names: list[str],
    test_size: float,
    tune_seed: int,
    lam_grid: list[float],
    cv_folds: int,
    selected_models: list[str],
    penalty_weights: dict[str, float] | None,
    force_tuning: bool,
) -> dict[str, object]:
    tuning_path = dataset_dir / "tuning" / f"p_1.00" / f"test_size_{test_size_label(test_size)}.json"
    cached: dict[str, object] | None = None
    cached_tuned_models: dict[str, dict[str, object]] = {}
    if tuning_path.exists():
        cached = normalize_tuning_result(json.loads(tuning_path.read_text()))
        cached_tuned_models = dict(cached.get("tuned_models") or {})
        cached_test_size = cached.get("test_size")
        if (
            not force_tuning
            and cached_test_size is not None
            and abs(float(cached_test_size) - float(test_size)) < 1e-12
            and all(model_name in cached_tuned_models for model_name in selected_models)
        ):
            payload = dict(cached)
            payload["tuned_models"] = {model_name: cached_tuned_models[model_name] for model_name in selected_models}
            return payload
        cached_models = list(cached_tuned_models.keys())
        requested_models = list(selected_models)
        print(
            f"Cached tuning model list mismatch for {dataset} test_size={test_size_label(test_size)}. "
            f"cached={cached_models}, requested={requested_models}. Recomputing requested models."
        )

    train_idx, _, _ = get_or_create_split_indices(
        split_root=SHARED_SPLIT_ROOT,
        dataset=dataset,
        n_samples=len(feature_df),
        event=event.astype(int),
        test_size=float(test_size),
        seed=int(tune_seed),
        tag=f"tune_seed_{int(tune_seed)}",
    )
    feature_train = feature_df.iloc[train_idx].reset_index(drop=True)
    time_train = time[train_idx]
    event_train = event[train_idx]

    tuned_models: dict[str, dict[str, object]] = {}
    for model_name in selected_models:
        tuned_models[model_name] = tune_model_spec(
            model_name=model_name,
            train_df=feature_train,
            time_train=time_train,
            event_train=event_train,
            feature_names=feature_names,
            lam_grid=lam_grid,
            cv_folds=cv_folds,
            seed=tune_seed,
            penalty_weights=penalty_weights,
        )

    merged_tuned_models = dict(cached_tuned_models)
    merged_tuned_models.update(tuned_models)
    payload = {
        "dataset": dataset,
        "test_size": float(test_size),
        "p_fraction": 1.0,
        "feature_count": int(len(feature_names)),
        "tune_seed": int(tune_seed),
        "lam_grid": [float(x) for x in lam_grid],
        "cv_folds": int(cv_folds),
        "tuned_models": merged_tuned_models,
    }
    write_json(tuning_path, payload)
    requested_payload = dict(payload)
    requested_payload["tuned_models"] = tuned_models
    return requested_payload


def fit_and_score_model(
    model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    time_train: np.ndarray,
    time_test: np.ndarray,
    event_train: np.ndarray,
    event_test: np.ndarray,
    feature_names: list[str],
    tuned_spec: dict[str, object],
    forest_trees: int,
    seed: int,
    penalty_weights: dict[str, float] | None,
    feature_scores: dict[str, float] | None,
    llm_prior_payloads: dict[str, dict[str, object]] | None,
    selector_frac: float,
    lmpriors_threshold: float,
) -> tuple[object | None, dict[str, float | None], list[dict[str, float | str]] | None, str | None]:
    try:
        model_feature_names = selected_features_for_model(
            model_name=model_name,
            feature_names=feature_names,
            llm_prior_payloads=llm_prior_payloads,
            selector_frac=selector_frac,
            lmpriors_threshold=lmpriors_threshold,
        )
        model_penalty_weights = None
        if penalty_weights is not None:
            model_penalty_weights = {name: float(penalty_weights.get(name, 1.0)) for name in model_feature_names}
        model_feature_scores = benchmark_feature_scores_for_model(
            model_name,
            train_df=train_df,
            event_train=event_train,
            feature_names=model_feature_names,
            direct_feature_scores=feature_scores,
        )
        x_train, x_test, feature_names_model, penalty_weights_model, transformed_to_original = prepare_model_inputs(
            model_name=model_name,
            train_df=train_df,
            test_df=test_df,
            feature_names=model_feature_names,
            penalty_weights=model_penalty_weights,
        )
        lam = float(tuned_spec.get("best_lambda")) if tuned_spec.get("best_lambda") is not None else 0.0
        model = fit_model_for_name(
            model_name=model_name,
            x_train=x_train,
            time_train=time_train,
            event_train=event_train,
            feature_names=feature_names_model,
            llm_ac_lam=lam,
            ac_lam=lam,
            forest_trees=int(forest_trees),
            seed=int(seed),
            penalty_weights=penalty_weights_model,
            feature_scores=model_feature_scores,
        )
        metrics = {
            "c_index": cindex(event_test, time_test, model.predict_risk(x_test)),
            "integrated_brier_score": integrated_brier(model, x_test, event_train, time_train, event_test, time_test),
        }
        importance = aggregate_feature_importance(model, feature_names_model, transformed_to_original)
        return model, metrics, importance, None
    except Exception as exc:
        return None, {"c_index": None, "integrated_brier_score": None}, None, f"{type(exc).__name__}: {exc}"


def load_existing_replication(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if "models" in payload and "comparisons" in payload:
        return payload
    return None


def summarize_replications(replications: list[dict[str, object]]) -> dict[str, object]:
    model_names = sorted({name for rep in replications for name in rep.get("models", {}).keys()})
    comparison_names = sorted({name for rep in replications for name in rep.get("comparisons", {}).keys()})
    model_summary: dict[str, object] = {}
    for model_name in model_names:
        model_summary[model_name] = {
            "failures": int(sum(1 for rep in replications if (rep.get("models", {}).get(model_name, {}) or {}).get("error"))),
            "c_index": mean_std([((rep.get("models", {}).get(model_name, {}) or {}).get("metrics", {}) or {}).get("c_index") for rep in replications]),
            "ibs": mean_std([((rep.get("models", {}).get(model_name, {}) or {}).get("metrics", {}) or {}).get("integrated_brier_score") for rep in replications]),
        }
    comparison_summary: dict[str, object] = {}
    for comp_name in comparison_names:
        comp_payloads = [(rep.get("comparisons", {}).get(comp_name) or {}) for rep in replications]
        comparison_summary[comp_name] = {
            "delta_c_index": mean_std([payload.get("delta_c_index") for payload in comp_payloads]),
            "delta_ibs": mean_std([payload.get("delta_integrated_brier_score") for payload in comp_payloads]),
        }
    return {
        "n_replications": int(len(replications)),
        "models": model_summary,
        "comparisons": comparison_summary,
    }


def run_single_replication(
    *,
    dataset: str,
    dataset_dir: Path,
    feature_df: pd.DataFrame,
    time: np.ndarray,
    event: np.ndarray,
    feature_names: list[str],
    tuning_result: dict[str, object],
    rep: int,
    seed: int,
    forest_trees: int,
    penalty_weights: dict[str, float] | None,
    feature_scores: dict[str, float] | None,
    llm_prior_payloads: dict[str, dict[str, object]] | None,
    selector_frac: float,
    lmpriors_threshold: float,
    existing_payload: dict[str, object] | None = None,
) -> dict[str, object]:
    test_size = float(tuning_result["test_size"])
    x_train_idx, x_test_idx, _ = get_or_create_split_indices(
        split_root=SHARED_SPLIT_ROOT,
        dataset=dataset,
        n_samples=len(feature_df),
        event=event.astype(int),
        test_size=float(test_size),
        seed=int(seed),
        tag=f"rep_{int(rep):03d}",
    )
    train_df = feature_df.iloc[x_train_idx].reset_index(drop=True)
    test_df = feature_df.iloc[x_test_idx].reset_index(drop=True)
    time_train, time_test = time[x_train_idx], time[x_test_idx]
    event_train, event_test = event[x_train_idx], event[x_test_idx]

    models_payload: dict[str, object] = dict((existing_payload or {}).get("models") or {})
    fitted_models: dict[str, object | None] = {}
    for model_name, tuned_spec in (tuning_result.get("tuned_models") or {}).items():
        selected_features = selected_features_for_model(
            model_name=model_name,
            feature_names=feature_names,
            llm_prior_payloads=llm_prior_payloads,
            selector_frac=selector_frac,
            lmpriors_threshold=lmpriors_threshold,
        )
        print(
            f"    [{dataset} rep {rep:03d}] fitting {model_name}: "
            f"selected_features={len(selected_features)}/{len(feature_names)}"
        )
        model_obj, metrics, importance, error = fit_and_score_model(
            model_name=model_name,
            train_df=train_df,
            test_df=test_df,
            time_train=time_train,
            time_test=time_test,
            event_train=event_train,
            event_test=event_test,
            feature_names=feature_names,
            tuned_spec=tuned_spec,
            forest_trees=forest_trees,
            seed=seed,
            penalty_weights=penalty_weights,
            feature_scores=feature_scores,
            llm_prior_payloads=llm_prior_payloads,
            selector_frac=selector_frac,
            lmpriors_threshold=lmpriors_threshold,
        )
        if error is None:
            print(
                f"    [{dataset} rep {rep:03d}] finished {model_name}: "
                f"C-index={metrics.get('c_index')}, IBS={metrics.get('integrated_brier_score')}"
            )
        else:
            print(f"    [{dataset} rep {rep:03d}] FAILED {model_name}: {error}")
        models_payload[model_name] = {
            "name": model_name,
            "best_lambda": tuned_spec.get("best_lambda"),
            "cv_c_index": tuned_spec.get("best_cv_cindex"),
            "metrics": metrics,
            "feature_importance": importance,
            "selected_features": selected_features,
            "error": error,
            "backbone": model_backbone_metadata(model_name, error=error),
        }
        fitted_models[model_name] = model_obj

    comparisons: dict[str, object] = {}
    for aug_model, baseline_candidates in MODEL_COMPARISON_BASELINES.items():
        if aug_model not in models_payload:
            continue
        baseline_model = next((name for name in baseline_candidates if name in models_payload), None)
        if baseline_model is None:
            continue
        base_metrics = models_payload[baseline_model]["metrics"]
        aug_metrics = models_payload[aug_model]["metrics"]
        base_ibs = base_metrics.get("integrated_brier_score")
        aug_ibs = aug_metrics.get("integrated_brier_score")
        comparisons[f"{aug_model}_vs_{baseline_model}"] = {
            "baseline": baseline_model,
            "augmented": aug_model,
            "delta_c_index": (
                float(aug_metrics["c_index"] - base_metrics["c_index"])
                if base_metrics.get("c_index") is not None and aug_metrics.get("c_index") is not None
                else None
            ),
            "delta_integrated_brier_score": (
                float(aug_ibs - base_ibs)
                if base_ibs is not None and aug_ibs is not None
                else None
            ),
        }

    payload = {
        "dataset": dataset,
        "rep": int(rep),
        "seed": int(seed),
        "test_size": float(test_size),
        "p_fraction": 1.0,
        "feature_count": int(len(feature_names)),
        "models": models_payload,
        "comparisons": comparisons,
    }
    rep_path = dataset_dir / "replications" / "p_1.00" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json"
    write_json(rep_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark survival baselines for KASurv.")
    parser.add_argument("--dataset", default="ADNI", choices=VALID_DATASETS)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--models", default=None)
    parser.add_argument("--weights-json", default=None)
    parser.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--test-sizes", default=DEFAULT_TEST_SIZES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cox-lam", type=float, default=1)
    parser.add_argument("--llm-ac-lam", type=float, default=None)
    parser.add_argument("--ac-lam", type=float, default=None)
    parser.add_argument("--lam-grid", default="0.001,0.01,0.1,0.5,1,5,10")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--forest-trees", type=int, default=50)
    parser.add_argument("--selector-frac", type=float, default=0.5)
    parser.add_argument("--lmpriors-threshold", type=float, default=0.2)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--tune-only", action="store_true")
    parser.add_argument("--full-eval", action="store_true")
    parser.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--tune-seed", type=int, default=DEFAULT_TUNE_SEED)
    parser.add_argument("--force-tuning", action="store_true")
    parser.add_argument("--force-replications", action="store_true")
    parser.add_argument("--force-llm-priors", action="store_true")
    args = parser.parse_args()

    if args.datasets is not None and not args.full_eval:
        parser.error("--datasets is only valid with --full-eval. Use --dataset for a single benchmark split.")

    if args.full_eval:
        run_full_eval(args)
        return

    dataset = str(args.dataset).upper()
    data_path = Path(args.data_path or default_data_path(dataset))
    work, feature_names = load_dataset_data(dataset, data_path)
    feature_df = work[feature_names].copy()
    time = work[TIME_COL].to_numpy(dtype=float)
    event = work[EVENT_COL].to_numpy(dtype=bool)
    selected_models = parse_models(args.models)
    need_custom = any(model in DIRECT_WEIGHT_MODELS for model in selected_models)

    penalty_weights: dict[str, float] | None = None
    feature_scores: dict[str, float] | None = None
    if need_custom:
        weights_path = Path(args.weights_json) if args.weights_json else Path(DEFAULT_WEIGHT_PATHS[dataset])
        if not weights_path.exists():
            raise ValueError(f"Weight file not found: {weights_path}")
        penalty_weights, feature_scores = load_custom_weights(weights_path, feature_names)
    else:
        weights_path = Path(args.weights_json) if args.weights_json else None

    run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(str(weights_path) if weights_path else None)
    selector_models = sorted({name for name in selected_models if selector_model_name(name) is not None})
    llm_prior_payloads: dict[str, dict[str, object]] = {}
    for model_name in selector_models:
        prior_name = selector_model_name(model_name)
        if prior_name is None:
            continue
        llm_prior_payloads[prior_name] = load_or_compute_llm_prior(
            prior_name=prior_name,
            run_root=run_dir,
            dataset=dataset,
            data_path=data_path,
            feature_names=feature_names,
            provider=args.provider,
            model=args.model,
            force_recompute=bool(args.force_llm_priors),
            lmpriors_threshold=float(args.lmpriors_threshold),
        )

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
    feature_importance: dict[str, list[dict[str, float | str]] | None] = {}
    model_backbone: dict[str, dict[str, object]] = {}
    model_selected_features: dict[str, list[str]] = {}
    progress = tqdm(selected_models, desc=f"Benchmark [{dataset}]", unit="model")
    for model_name in progress:
        progress.set_postfix_str(model_name)
        try:
            model_selected_features[model_name] = selected_features_for_model(
                model_name=model_name,
                feature_names=feature_names,
                llm_prior_payloads=llm_prior_payloads,
                selector_frac=float(args.selector_frac),
                lmpriors_threshold=float(args.lmpriors_threshold),
            )
            print(
                f"Running {model_name}: selected_features="
                f"{len(model_selected_features[model_name])}/{len(feature_names)}"
            )
            model_feature_scores = benchmark_feature_scores_for_model(
                model_name,
                train_df=train_df,
                event_train=event_train,
                feature_names=model_selected_features[model_name],
                direct_feature_scores=feature_scores,
            )
            x_train, x_test, feature_names_model, penalty_weights_model, transformed_to_original = prepare_model_inputs(
                model_name=model_name,
                train_df=train_df,
                test_df=test_df,
                feature_names=model_selected_features[model_name],
                penalty_weights={name: float(penalty_weights.get(name, 1.0)) for name in model_selected_features[model_name]} if penalty_weights is not None else None,
            )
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
                feature_scores=model_feature_scores,
            )
            results[model_name] = {
                "c_index": cindex(event_test, time_test, model.predict_risk(x_test)),
                "integrated_brier_score": integrated_brier(
                    model, x_test, event_train, time_train, event_test, time_test
                ),
            }
            feature_importance[model_name] = aggregate_feature_importance(
                model, feature_names_model, transformed_to_original
            )
            model_backbone[model_name] = model_backbone_metadata(model_name)
            print(
                f"Completed {model_name}: "
                f"C-index={results[model_name]['c_index']}, "
                f"IBS={results[model_name]['integrated_brier_score']}"
            )
        except Exception as exc:
            model_selected_features[model_name] = selected_features_for_model(
                model_name=model_name,
                feature_names=feature_names,
                llm_prior_payloads=llm_prior_payloads,
                selector_frac=float(args.selector_frac),
                lmpriors_threshold=float(args.lmpriors_threshold),
            )
            error = f"{type(exc).__name__}: {exc}"
            results[model_name] = {
                "c_index": None,
                "integrated_brier_score": None,
            }
            feature_importance[model_name] = None
            model_backbone[model_name] = model_backbone_metadata(model_name, error=error)
            print(f"FAILED {model_name}: {error}")

    print("Test-set metrics")
    for name, metric_dict in results.items():
        c_value = metric_dict["c_index"]
        c_text = f"{c_value:.4f}" if c_value is not None else "NA"
        ibs_value = metric_dict["integrated_brier_score"]
        ibs_text = str(ibs_value) if ibs_value is not None else "NA"
        print(f"  {name}: C-index={c_text}, IBS={ibs_text}")

    if args.output_json:
        result_path = Path(args.output_json)
        result_path.parent.mkdir(parents=True, exist_ok=True)
    else:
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
        "provider": args.provider,
        "model": args.model,
        "selector_frac": float(args.selector_frac),
        "lmpriors_threshold": float(args.lmpriors_threshold),
        "feature_names": feature_names,
        "results": results,
        "feature_importance": feature_importance,
        "model_backbone": model_backbone,
        "model_selected_features": model_selected_features,
        "llm_prior_payloads": llm_prior_payloads,
    }
    if penalty_weights is not None:
        payload["penalty_weights"] = penalty_weights
    if feature_scores is not None:
        payload["feature_scores"] = feature_scores
    write_json(result_path, payload)
    print(f"Saved benchmark results: {result_path}")


if __name__ == "__main__":
    main()
