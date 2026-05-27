from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from kasurv import KnowledgeGraph, build
from kasurv.dataset_registry import default_data_path, model_feature_columns, stage1_dataset
from kasurv.shared_splits import get_or_create_split_indices
from kasurv.stage2 import LLMClient
from kasurv.stage4 import (
    fit_knowledge_random_survival_forest,
    fit_random_survival_forest,
)
from kasurv.verification import compute_conflict_gated_priors, conflict_feature_keys, scale_feature_weights_01, verification_tuple


TIME_COL = "duration"
EVENT_COL = "event"
DEFAULT_MODELS = [
    "ka_random_survival_forest",
]
DEFAULT_ABLATION_MODELS = [
    "random_survival_forest",
    "direct_llm_weighted_rsf",
    "literature_only_rsf",
    "pilot_only_weighted_rsf",
    "literature_pilot_rsf",
    "kasurv_rsf_without_conflict_gate",
    "kasurv_rsf_without_degeneracy_check",
    "kasurv_rsf_without_exploration",
    "ka_random_survival_forest",
]
BASELINE_MODELS = [
    "random_survival_forest",
]
MODEL_COMPARISONS = {
    "ka_random_survival_forest": "random_survival_forest",
    "direct_llm_weighted_rsf": "random_survival_forest",
    "literature_only_rsf": "random_survival_forest",
    "pilot_only_weighted_rsf": "random_survival_forest",
    "literature_pilot_rsf": "random_survival_forest",
    "kasurv_rsf_without_conflict_gate": "random_survival_forest",
    "kasurv_rsf_without_degeneracy_check": "random_survival_forest",
    "kasurv_rsf_without_exploration": "random_survival_forest",
}
MODEL_DISPLAY = {
    "coxph": "CoxPH",
    "llm_ac": "LLM based Adaptive CoxPH",
    "ac": "Adaptive CoxPH",
    "rsf": "RSF",
    "enriched_rsf": "Enriched RSF",
    "llm_score": "LLM-Score RSF",
    "llm_rank": "LLM-Rank RSF",
    "lmpriors": "LMPriors RSF",
    "random_survival_forest": "RSF",
    "llm_rsf": "LLM based Random Survival Forest",
    "direct_llm_weighted_rsf": "Direct LLM-Weighted RSF",
    "literature_only_rsf": "Literature-Only RSF",
    "pilot_only_weighted_rsf": "Pilot-Only Weighted RSF",
    "literature_pilot_rsf": "Literature+Pilot RSF",
    "kasurv_rsf_without_conflict_gate": "KASurv-RSF w/o Conflict Gate",
    "kasurv_rsf_without_degeneracy_check": "KASurv-RSF w/o Degeneracy Check",
    "kasurv_rsf_without_exploration": "KASurv-RSF w/o Exploration",
    "ka_random_survival_forest": "KA-RSF",
}
DIRECT_LLM_WEIGHT_PATHS = {
    "ADNI": "data/ADNI/direct_weights_from_llm.json",
    "METABRIC": "data/METABRIC/direct_weights_from_llm_reduced.json",
    "NKI70": "data/NKI70/direct_weights_from_llm.json",
    "SUPPORT": "data/SUPPORT/direct_weights_from_llm.json",
    "RHC": "data/RHC/direct_weights_from_llm.json",
}
RESULTS_ROOT = Path("results/examples")
EVAL_ROOT = RESULTS_ROOT / "eval"
ABLATION_ROOT = RESULTS_ROOT / "ablation"
SUPPORTED_DATASETS = ["ADNI", "METABRIC", "NKI70", "TCGA", "SUPPORT", "RHC"]
DEFAULT_TEST_SIZES = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95"
DEFAULT_P_FRACTIONS = "1.0"
DEFAULT_N_REPS = 50
DEFAULT_BASE_SEED = 2026
DEFAULT_SUMMARY_PATH = RESULTS_ROOT / "summary.json"
PLOT_EXCLUDED_MODELS = {"ka_group_random_survival_forest", "ka_adaptive_group_lasso_cox", "ka_adaptive_lasso_cox"}
SHARED_SPLIT_ROOT = RESULTS_ROOT / "shared_splits"
PLOT_BENCHMARK_MODELS = {"rsf", "enriched_rsf", "llm_score", "llm_rank", "lmpriors"}
PLOT_EVAL_MODELS = {"ka_random_survival_forest"}
PLOT_ABLATION_MODELS = set(DEFAULT_ABLATION_MODELS)
ANCHOR_IMPUTE_CACHE_PREFIX = "llm_anchor_imputed_scores"


def load_dataset_data(dataset: str, csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    dataset = str(dataset).upper()
    df = pd.read_csv(csv_path, low_memory=False)
    feature_names = model_feature_columns(dataset, csv_path)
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
        raise ImportError("scikit-survival is required for the example. Install it with: pip install scikit-survival") from exc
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
        raise ImportError("scikit-survival is required for the example. Install it with: pip install scikit-survival") from exc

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

    # scikit-survival requires evaluation times to lie within the test
    # follow-up interval, and the upper endpoint must be strictly below the
    # maximum test follow-up time. Use the train event range to avoid
    # extrapolation, then clip to the strict interior of the test interval.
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


def summarize_scores(title: str, values: dict[str, float]) -> None:
    print(f"\n{title}")
    for key, value in sorted(values.items()):
        print(f"  {key}: {value:.4f}")


def summarize_source_counts(title: str, values: dict[str, str]) -> None:
    print(f"\n{title}")
    counts: dict[str, int] = {}
    for source in values.values():
        counts[str(source)] = counts.get(str(source), 0) + 1
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")


def print_rsf_fallback_diagnostics(title: str, gating_info: dict[str, object]) -> None:
    diagnostics = dict(gating_info.get("diagnostics", {}) or {})
    literature_diag = dict(diagnostics.get("literature_signal_diagnostics", {}) or {})
    external_mode = diagnostics.get("external_score_mode")
    print(f"\n{title}")
    if literature_diag:
        print(
            "  literature_signal:"
            f" degenerate={literature_diag.get('degenerate')}"
            f", dominant_value_fraction={literature_diag.get('dominant_value_fraction')}"
            f", nontrivial_fraction={literature_diag.get('nontrivial_fraction')}"
            f", unique_rounded={literature_diag.get('unique_rounded')}"
            f", std={literature_diag.get('std')}"
        )
    if external_mode is not None:
        print(f"  external_score_mode: {external_mode}")
    external_source = diagnostics.get("external_score_source")
    if isinstance(external_source, dict) and external_source:
        summarize_source_counts("External score source counts", external_source)
    rsf_source = diagnostics.get("rsf_source")
    if isinstance(rsf_source, dict) and rsf_source:
        summarize_source_counts("Final RSF source counts", rsf_source)
    external_scores = diagnostics.get("external_scores")
    if isinstance(external_scores, dict) and external_scores:
        summarize_scores("Feature-level post-fallback external RSF scores", external_scores)


def _nki70_example_candidates(stage1_payload: dict[str, object], score_bundle: dict[str, object]) -> list[str]:
    features = dict(stage1_payload.get("features", {}) or {})
    support_counts = dict(score_bundle.get("support_counts", {}) or {})
    by_kind: dict[str, list[str]] = {"curated_clinical": [], "gene_expression": [], "probe_like": []}
    for key, record in features.items():
        kind = str((record.get("feature", {}) or {}).get("debug_kind") or "")
        if kind in by_kind:
            by_kind[kind].append(key)

    selected: list[str] = []
    if by_kind["curated_clinical"]:
        selected.append("ER" if "ER" in by_kind["curated_clinical"] else sorted(by_kind["curated_clinical"])[0])
    supported_genes = sorted(
        by_kind["gene_expression"],
        key=lambda name: (-int(support_counts.get(name, 0)), name),
    )
    supported_genes = [name for name in supported_genes if int(support_counts.get(name, 0)) > 0]
    if supported_genes:
        selected.append(supported_genes[0])
    unsupported_probes = sorted(
        by_kind["probe_like"],
        key=lambda name: (int(support_counts.get(name, 0)), name),
    )
    unsupported_probes = [name for name in unsupported_probes if int(support_counts.get(name, 0)) == 0]
    if unsupported_probes:
        selected.append(unsupported_probes[0])
    if not selected:
        selected = sorted(features)[:3]
    return list(dict.fromkeys(selected))


def print_nki70_debug_examples(
    *,
    stage1_payload: dict[str, object],
    stage2_payload: dict[str, object],
    score_bundle: dict[str, object],
    anchor_imputed: dict[str, object],
) -> None:
    examples = _nki70_example_candidates(stage1_payload, score_bundle)
    if not examples:
        return

    support_counts = dict(score_bundle.get("support_counts", {}) or {})
    kept_counts = dict(score_bundle.get("kept_counts", {}) or {})
    literature_scores = literature_score_map(examples, score_bundle)
    raw_scores = dict(score_bundle.get("raw_scores", {}) or {})
    imputed_scores = dict((anchor_imputed.get("scores", {}) or {}))
    stage2_features = dict(stage2_payload.get("features", {}) or {})

    print("\nNKI70 step-by-step examples")
    for key in examples:
        stage1_record = (stage1_payload.get("features", {}) or {}).get(key, {}) or {}
        feature_meta = dict(stage1_record.get("feature", {}) or {})
        stage2_record = stage2_features.get(key, {}) or {}
        aggregate = dict(stage2_record.get("aggregate", {}) or {})
        print(f"\n  {key}")
        print(
            f"    Step 0 mapping: kind={feature_meta.get('debug_kind')} "
            f"display_name={feature_meta.get('display_name', feature_meta.get('query'))}"
        )
        print(
            f"    Step 1 query: selected_query={feature_meta.get('selected_query')} "
            f"query_terms={feature_meta.get('query_terms')}"
        )
        print(
            f"    Step 1 retrieval: pubmed_fallback_used={bool((stage1_record.get('pubmed_fallback', {}) or {}).get('used'))} "
            f"n_pmids={len(((stage1_record.get('pubmed_fallback', {}) or {}).get('pmids') or []))}"
        )
        print(
            f"    Step 2 canonicalization: route={stage2_record.get('route')} "
            f"decision={stage2_record.get('feature_match_decision')} "
            f"kept={aggregate.get('n_kept_papers', 0)} support={aggregate.get('n_supporting_papers', 0)} "
            f"contradict={aggregate.get('n_contradicting_papers', 0)}"
        )
        print(
            f"    Step 3 KG score: raw={float(raw_scores.get(key, 0.0)):.4f} "
            f"normalized={float(literature_scores.get(key, 0.0)):.4f} "
            f"support_docs={int(support_counts.get(key, 0))} kept_docs={int(kept_counts.get(key, 0))}"
        )
        if key in imputed_scores:
            print(f"    Step 4 impute: anchor_imputed_score={float(imputed_scores[key]):.4f}")
        else:
            print("    Step 4 impute: not needed")


def parse_models(value: str | None) -> list[str]:
    if not value:
        return list(DEFAULT_MODELS)
    items = [item.strip() for item in value.split(",") if item.strip()]
    invalid = sorted(set(items) - set(DEFAULT_MODELS))
    if invalid:
        raise ValueError(f"Unknown model names: {', '.join(invalid)}")
    return items


def parse_datasets(value: str | None) -> list[str]:
    if not value:
        return list(SUPPORTED_DATASETS)
    items = [item.strip().upper() for item in value.split(",") if item.strip()]
    invalid = sorted(set(items) - set(SUPPORTED_DATASETS))
    if invalid:
        raise ValueError(f"Unknown dataset names: {', '.join(invalid)}")
    return items


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def default_run_dir(tag: str) -> Path:
    return EVAL_ROOT / tag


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


def format_test_tick(value: float) -> str:
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


HIDDEN_PLOT_TEST_TICKS = {0.85, 0.9}


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text())


def model_metrics(model, x_test: np.ndarray, time_train: np.ndarray, event_train: np.ndarray, time_test: np.ndarray, event_test: np.ndarray) -> dict[str, float | None]:
    return {
        "c_index": cindex(event_test, time_test, model.predict_risk(x_test)),
        "integrated_brier_score": integrated_brier(
            model,
            x_test,
            event_train,
            time_train,
            event_test,
            time_test,
        ),
    }


def importance_map(model, feature_names: list[str]) -> dict[str, float]:
    return {
        feature_name: float(value)
        for feature_name, value in zip(feature_names, model.feature_importance(), strict=False)
    }


def normalize_positive_scores(scores: dict[str, float], feature_names: list[str]) -> dict[str, float]:
    cleaned = {
        name: max(float(scores.get(name, 0.0)), 0.0)
        for name in feature_names
    }
    vmax = max(cleaned.values(), default=0.0)
    if vmax <= 0.0:
        return {name: 0.0 for name in feature_names}
    return {name: float(cleaned[name] / vmax) for name in feature_names}


def compute_enriched_rsf_feature_scores_main(
    x_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    try:
        from scipy.stats import chi2_contingency, ttest_ind
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scipy is required. Install it with: pip install scipy") from exc

    train_df = pd.DataFrame(np.asarray(x_train, dtype=float), columns=feature_names)
    labels = np.asarray(event_train, dtype=int)
    if len(np.unique(labels)) < 2:
        return {name: 0.0 for name in feature_names}

    scores: dict[str, float] = {}
    for feature_name in feature_names:
        series = train_df[feature_name]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").astype(float)
            pos = values[labels == 1]
            neg = values[labels == 0]
            if float(values.nunique(dropna=True)) <= 1 or len(pos) < 2 or len(neg) < 2:
                scores[feature_name] = 0.0
                continue
            try:
                stat = ttest_ind(pos, neg, equal_var=False, nan_policy="omit")
                p_value = float(stat.pvalue)
            except Exception:
                scores[feature_name] = 0.0
                continue
        else:
            values = series.astype(str)
            categories = sorted(values.dropna().unique().tolist())
            if len(categories) <= 1:
                scores[feature_name] = 0.0
                continue
            contingency = pd.crosstab(values, labels)
            if contingency.shape[0] <= 1 or contingency.shape[1] <= 1:
                scores[feature_name] = 0.0
                continue
            try:
                _, p_value, _, _ = chi2_contingency(contingency.to_numpy(dtype=float))
            except Exception:
                scores[feature_name] = 0.0
                continue

        if not np.isfinite(p_value):
            scores[feature_name] = 0.0
            continue
        scores[feature_name] = float(-np.log10(float(np.clip(p_value, 1e-300, 1.0))))
    return normalize_positive_scores(scores, feature_names)


def rank_positions(scores: dict[str, float], feature_names: list[str]) -> dict[str, int]:
    ordered = sorted(feature_names, key=lambda name: (-float(scores.get(name, 0.0)), name))
    return {name: idx for idx, name in enumerate(ordered)}


def spearman_from_positions(pos_a: dict[str, int], pos_b: dict[str, int], feature_names: list[str]) -> float:
    n = len(feature_names)
    if n <= 1:
        return 1.0
    a = np.asarray([float(pos_a[name]) for name in feature_names], dtype=float)
    b = np.asarray([float(pos_b[name]) for name in feature_names], dtype=float)
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def metrics_sort_key(metrics: dict[str, float | None]) -> tuple[float, float]:
    c_index = metrics.get("c_index")
    ibs = metrics.get("integrated_brier_score")
    c_val = float(c_index) if c_index is not None else float("-inf")
    ibs_val = float(ibs) if ibs is not None else float("inf")
    return (c_val, -ibs_val)


def pick_best(metrics_by_name: dict[str, dict[str, float | None]]) -> tuple[str, dict[str, float | None]] | tuple[None, None]:
    if not metrics_by_name:
        return None, None
    name, metrics = max(metrics_by_name.items(), key=lambda item: metrics_sort_key(item[1]))
    return name, metrics


def family_for_model(model_name: str) -> str:
    if "forest" in model_name:
        return "forest"
    return "cox"


def test_size_label(test_size: float) -> str:
    return f"{float(test_size):.2f}".rstrip("0").rstrip(".")


def p_fraction_label(p_fraction: float) -> str:
    return f"{float(p_fraction):.2f}"


def load_direct_llm_priors(dataset: str, feature_names: list[str]) -> tuple[dict[str, float], dict[str, float]] | None:
    path_str = DIRECT_LLM_WEIGHT_PATHS.get(str(dataset).upper())
    if not path_str:
        return None
    path = Path(path_str)
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    penalty_weights = payload.get("penalty_weights", payload)
    feature_scores = payload.get("feature_scores", payload)
    penalty_map = {name: float(penalty_weights.get(name, 1.0)) for name in feature_names}
    score_map = {name: float(feature_scores.get(name, 0.0)) for name in feature_names}
    return penalty_map, score_map


def chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _feature_metadata(dataset: str, data_path: Path) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    payload = stage1_dataset(dataset, data_path)
    return dict(payload.get("features", {}) or {}), dict(payload.get("outcome", {}) or {})


def _select_anchor_features(
    feature_names: list[str],
    literature_scores: dict[str, float],
    support_counts: dict[str, int],
    feature_meta: dict[str, dict[str, object]],
    *,
    per_bucket: int = 3,
) -> list[str]:
    supported = [name for name in feature_names if int(support_counts.get(name, 0)) > 0]
    supported = sorted(supported, key=lambda name: float(literature_scores.get(name, 0.0)))
    if not supported:
        return []

    def pick(indices: list[int]) -> list[str]:
        out: list[str] = []
        for idx in indices:
            if 0 <= idx < len(supported):
                candidate = supported[idx]
                if candidate not in out:
                    out.append(candidate)
        return out

    n = len(supported)
    low_idx = list(range(min(per_bucket, n)))
    mid_center = n // 2
    mid_start = max(0, mid_center - per_bucket // 2)
    mid_idx = list(range(mid_start, min(mid_start + per_bucket, n)))
    high_idx = list(range(max(0, n - per_bucket), n))
    anchors = pick(low_idx) + [x for x in pick(mid_idx) if x not in pick(low_idx)] + [x for x in pick(high_idx) if x not in pick(low_idx) and x not in pick(mid_idx)]
    anchors = [name for name in anchors if name in feature_meta]
    return anchors


def _anchor_prompt(
    *,
    dataset: str,
    outcome: dict[str, object],
    anchor_features: list[str],
    missing_features: list[str],
    literature_scores: dict[str, float],
    support_counts: dict[str, int],
    feature_meta: dict[str, dict[str, object]],
) -> str:
    anchor_lines = []
    for name in anchor_features:
        meta = feature_meta.get(name, {})
        anchor_lines.append(
            f"- {name}: label={meta.get('name', name)}; definition={meta.get('definition', '')}; "
            f"kg_score={float(literature_scores.get(name, 0.0)):.4f}; supporting_docs={int(support_counts.get(name, 0))}"
        )
    missing_lines = []
    for name in missing_features:
        meta = feature_meta.get(name, {})
        missing_lines.append(
            f"- {name}: label={meta.get('name', name)}; definition={meta.get('definition', '')}"
        )
    return (
        f"We are scoring feature relevance for survival prediction in the {dataset} dataset.\n\n"
        f"Outcome:\n"
        f"- name: {outcome.get('name', '')}\n"
        f"- definition: {outcome.get('definition', '')}\n\n"
        "Below are anchor features that already have literature-derived knowledge-graph scores on a 0 to 1 scale, "
        "where higher means stronger evidence-supported relevance to the outcome.\n"
        "Use these anchors to place missing features on the same relative scale.\n\n"
        "Anchor features:\n"
        + "\n".join(anchor_lines)
        + "\n\n"
        "The following features have zero supporting documents in the knowledge graph. "
        "For each one, infer a relative feature-to-outcome score on the same 0 to 1 scale as the anchors. "
        "Do not make all scores the same. Use domain knowledge and the anchor ordering. "
        "Keep the scores calibrated to the anchors rather than inventing a new scale.\n\n"
        "Missing features:\n"
        + "\n".join(missing_lines)
        + "\n\n"
        'Return only valid JSON with this schema: {"scores": {"feature_key": {"score": <0_to_1>, "confidence": <0_to_1>, "reason": "<short>"}}}'
    )


def compute_anchor_imputed_scores(
    *,
    dataset: str,
    data_path: Path,
    feature_names: list[str],
    literature_scores: dict[str, float],
    support_counts: dict[str, int],
    provider: str,
    model: str,
    cache_path: Path,
) -> dict[str, object]:
    feature_meta, outcome = _feature_metadata(dataset, data_path)
    missing_features = [name for name in feature_names if int(support_counts.get(name, 0)) == 0 and name in feature_meta]
    anchor_features = _select_anchor_features(feature_names, literature_scores, support_counts, feature_meta)
    if not missing_features or len(anchor_features) < 3:
        payload = {
            "dataset": dataset,
            "provider": provider,
            "model": model,
            "anchors": anchor_features,
            "missing_features": missing_features,
            "scores": {},
            "confidence": {},
            "reason": "insufficient_missing_features_or_anchors",
        }
        write_json(cache_path, payload)
        return payload

    client = LLMClient(provider, model)
    scores: dict[str, float] = {}
    confidence: dict[str, float] = {}
    reasons: dict[str, str] = {}
    for batch in chunked(missing_features, 12):
        prompt = _anchor_prompt(
            dataset=dataset,
            outcome=outcome,
            anchor_features=anchor_features,
            missing_features=batch,
            literature_scores=literature_scores,
            support_counts=support_counts,
            feature_meta=feature_meta,
        )
        response = client.json_response(prompt)
        response_scores = dict(response.get("scores", {}) or {})
        for feature_name in batch:
            record = dict(response_scores.get(feature_name, {}) or {})
            score_val = float(record.get("score", 0.0))
            conf_val = float(record.get("confidence", 0.5))
            scores[feature_name] = float(max(0.0, min(1.0, score_val)))
            confidence[feature_name] = float(max(0.0, min(1.0, conf_val)))
            reasons[feature_name] = str(record.get("reason", ""))

    payload = {
        "dataset": dataset,
        "provider": provider,
        "model": model,
        "anchors": anchor_features,
        "missing_features": missing_features,
        "scores": scores,
        "confidence": confidence,
        "reasons": reasons,
    }
    write_json(cache_path, payload)
    return payload


def load_or_compute_anchor_imputed_scores(
    *,
    dataset: str,
    data_path: Path,
    feature_names: list[str],
    literature_scores: dict[str, float],
    support_counts: dict[str, int],
    provider: str,
    model: str,
    run_dir: Path,
    force_recompute: bool = False,
) -> dict[str, object]:
    cache_path = run_dir / f"{ANCHOR_IMPUTE_CACHE_PREFIX}_{provider}.json"
    if cache_path.exists() and not force_recompute:
        return json.loads(cache_path.read_text())
    return compute_anchor_imputed_scores(
        dataset=dataset,
        data_path=data_path,
        feature_names=feature_names,
        literature_scores=literature_scores,
        support_counts=support_counts,
        provider=provider,
        model=model,
        cache_path=cache_path,
    )


def parse_setting_label(value: str, prefix: str) -> float:
    if not value.startswith(prefix):
        raise ValueError(f"Expected label starting with {prefix!r}, got {value!r}")
    return float(value[len(prefix):])


def build_summary_from_existing(results_root: Path) -> dict[str, object]:
    summary: dict[str, object] = {
        "roots": {
            "eval": str((results_root / "eval").resolve()),
            "benchmark": str((results_root / "benchmark").resolve()),
            "ablation": str((results_root / "ablation").resolve()),
        },
        "sources": {},
    }
    for source in ["eval", "benchmark", "ablation"]:
        source_root = results_root / source
        source_payload: dict[str, object] = {}
        if source_root.exists():
            for dataset_dir in sorted(source_root.iterdir()):
                if not dataset_dir.is_dir():
                    continue
                dataset_summary_path = dataset_dir / "dataset_summary.json"
                if not dataset_summary_path.exists():
                    continue
                dataset_summary = json.loads(dataset_summary_path.read_text())
                dataset_name = str(dataset_summary.get("dataset") or dataset_dir.name).upper()
                source_payload[dataset_name] = dataset_summary
        summary["sources"][source] = source_payload
    return summary


def flatten_summary(summary: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    sources = summary.get("sources", {})
    for source, source_payload in sources.items():
        if not isinstance(source_payload, dict):
            continue
        for dataset, dataset_summary in source_payload.items():
            if not isinstance(dataset_summary, dict):
                continue
            settings = dataset_summary.get("settings", {})
            for p_key, p_payload in settings.items():
                if not isinstance(p_payload, dict):
                    continue
                p_fraction = parse_setting_label(str(p_key), "p_")
                for t_key, setting_payload in p_payload.items():
                    if not isinstance(setting_payload, dict):
                        continue
                    test_size = parse_setting_label(str(t_key), "test_size_")
                    rows.append(
                        {
                            "source": str(source),
                            "dataset": str(dataset),
                            "p_fraction": float(p_fraction),
                            "test_size": float(test_size),
                            "setting": setting_payload,
                        }
                    )
    rows.sort(key=lambda row: (str(row["source"]), str(row["dataset"]), float(row["p_fraction"]), float(row["test_size"])))
    return rows


def model_family_for_plot(model_name: str) -> str:
    name = str(model_name).lower()
    if name in {"llm_score", "llm_rank", "lmpriors"}:
        return "forest"
    if "rsf" in name or "forest" in name:
        return "forest"
    return "cox"


def _plot_line_with_band(ax, x: np.ndarray, y: np.ndarray, y_std: np.ndarray | None, label: str, color: str) -> None:
    is_ours = label == "Ours (RSF)"
    ax.plot(
        x,
        y,
        marker="s" if is_ours else "o",
        linewidth=3.2 if is_ours else 2.0,
        linestyle="--" if is_ours else "-",
        label=label,
        color="#000000" if is_ours else color,
        zorder=5 if is_ours else 2,
    )


def _legend_unique(ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    unique: dict[str, object] = {}
    for handle, label in zip(handles, labels, strict=False):
        if label not in unique:
            unique[label] = handle
    ax.legend(list(unique.values()), list(unique.keys()), fontsize=8)


def _legend_sort_key(label: str) -> tuple[int, str]:
    if label == "RSF":
        return (-1, label)
    if label == "KA-RSF":
        return (1, label)
    return (0, label)


def plot_results(args: argparse.Namespace) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib is required for plotting. Install it with: pip install matplotlib") from exc

    results_root = Path(args.results_root or RESULTS_ROOT)
    summary_path = Path(args.summary or DEFAULT_SUMMARY_PATH)
    summary = build_summary_from_existing(results_root)
    write_json(summary_path, summary)
    rows = flatten_summary(summary)
    if not rows:
        raise ValueError(f"No plottable rows found under {results_root}")

    output_dir = Path(args.output_dir) if args.output_dir else summary_path.parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    palette = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    ]
    datasets = sorted({str(row["dataset"]) for row in rows})
    datasets = [name for name in datasets if name in {"ADNI", "METABRIC", "NKI70", "TCGA"}]
    p_fractions = sorted({float(row["p_fraction"]) for row in rows})
    preferred_order = ["ADNI", "METABRIC", "NKI70", "TCGA"]
    ordered_datasets = [name for name in preferred_order if name in datasets] + [name for name in datasets if name not in preferred_order]
    axis_label_fontsize = 13
    dataset_title_fontsize = 14
    tick_fontsize = 11

    def collect_source_dataset_payload(
        *,
        dataset: str,
        p_fraction: float,
        source_slug: str,
    ) -> tuple[np.ndarray, dict[float, dict[str, object]]]:
        dataset_subset = [
            row for row in rows
            if str(row["dataset"]) == dataset
            and float(row["p_fraction"]) == float(p_fraction)
        ]
        if source_slug == "benchmark":
            subset = [row for row in dataset_subset if str(row["source"]) in {"benchmark", "eval"}]
        else:
            subset = [row for row in dataset_subset if str(row["source"]) == source_slug]
        by_test_size: dict[float, dict[str, object]] = {}
        for row in subset:
            test_size = float(row["test_size"])
            source = str(row["source"])
            rep = (row.get("setting", {}) or {}).get("replication_summary", {}) or {}
            bucket = by_test_size.setdefault(test_size, {"models": {}})
            models_bucket = bucket["models"]
            for model_name, model_summary in ((rep.get("models") or {}).items()):
                if model_name in PLOT_EXCLUDED_MODELS:
                    continue
                if source_slug == "benchmark":
                    if source == "benchmark":
                        if model_name not in PLOT_BENCHMARK_MODELS:
                            continue
                    elif source == "eval":
                        if model_name not in PLOT_EVAL_MODELS:
                            continue
                    else:
                        continue
                elif source_slug == "eval":
                    if model_name not in PLOT_EVAL_MODELS:
                        continue
                elif source_slug == "ablation":
                    if model_name not in PLOT_ABLATION_MODELS:
                        continue
                models_bucket[model_name] = model_summary
        x = np.asarray(sorted(by_test_size.keys()), dtype=float)
        return x, by_test_size

    def make_combined_figure(*, source_slug: str, family: str, title_prefix: str) -> None:
        family_models_by_dataset: dict[str, list[str]] = {}
        x_by_dataset: dict[str, np.ndarray] = {}
        buckets_by_dataset: dict[str, dict[float, dict[str, object]]] = {}
        union_models: set[str] = set()

        for dataset in ordered_datasets:
            x, by_test_size = collect_source_dataset_payload(dataset=dataset, p_fraction=1.0, source_slug=source_slug)
            if x.size == 0:
                continue
            model_names = sorted({
                model_name
                for bucket in by_test_size.values()
                for model_name in bucket["models"].keys()
                if model_family_for_plot(model_name) == family
            })
            if not model_names:
                continue
            x_by_dataset[dataset] = x
            buckets_by_dataset[dataset] = by_test_size
            family_models_by_dataset[dataset] = model_names
            union_models.update(model_names)

        active_datasets = [dataset for dataset in ordered_datasets if dataset in family_models_by_dataset]
        if not active_datasets:
            return

        all_x_ticks = sorted({
            float(v)
            for dataset in active_datasets
            for v in x_by_dataset[dataset].tolist()
            if float(v) not in HIDDEN_PLOT_TEST_TICKS
        })
        x_tick_labels = [format_test_tick(v) for v in all_x_ticks]
        ordered_union_models = sorted(union_models)
        color_map = {name: palette[idx % len(palette)] for idx, name in enumerate(ordered_union_models)}

        fig, axes = plt.subplots(
            2,
            len(active_datasets),
            figsize=(15.2, 5.2),
            constrained_layout=True,
            squeeze=False,
        )

        for col_idx, dataset in enumerate(active_datasets):
            x = x_by_dataset[dataset]
            by_test_size = buckets_by_dataset[dataset]
            model_names = family_models_by_dataset[dataset]

            def model_series(model_name: str, metric_key: str) -> np.ndarray:
                values = []
                for test_size in x:
                    model_summary = (by_test_size.get(float(test_size), {}).get("models", {}) or {}).get(model_name, {})
                    metric_summary = model_summary.get(metric_key) or {}
                    values.append(metric_summary.get("mean"))
                return np.asarray([float(v) if v is not None else np.nan for v in values], dtype=float)

            top_ax = axes[0, col_idx]
            bottom_ax = axes[1, col_idx]

            for model_name in model_names:
                label = MODEL_DISPLAY.get(model_name, model_name)
                c_mean = model_series(model_name, "c_index")
                ibs_mean = model_series(model_name, "ibs")
                if np.any(np.isfinite(c_mean)):
                    _plot_line_with_band(top_ax, x, c_mean, None, label, color_map[model_name])
                if np.any(np.isfinite(ibs_mean)):
                    _plot_line_with_band(bottom_ax, x, ibs_mean, None, label, color_map[model_name])

            top_ax.set_title(dataset, fontsize=dataset_title_fontsize)
            top_ax.grid(alpha=0.25)
            bottom_ax.grid(alpha=0.25)
            top_ax.set_xticks(all_x_ticks, x_tick_labels)
            bottom_ax.set_xticks(all_x_ticks, x_tick_labels)
            top_ax.tick_params(labelsize=tick_fontsize)
            bottom_ax.tick_params(labelsize=tick_fontsize)
            bottom_ax.set_xlabel("Test set proportion", fontsize=axis_label_fontsize)

            if col_idx == 0:
                top_ax.set_ylabel("Mean C-index", fontsize=axis_label_fontsize)
                bottom_ax.set_ylabel("Mean Integrated Brier Score", fontsize=axis_label_fontsize)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        unique: dict[str, object] = {}
        for dataset in active_datasets:
            for ax in (axes[0, active_datasets.index(dataset)], axes[1, active_datasets.index(dataset)]):
                h, l = ax.get_legend_handles_labels()
                for handle, label in zip(h, l, strict=False):
                    if label not in unique:
                        unique[label] = handle
        if unique:
            ordered_labels = sorted(unique.keys(), key=_legend_sort_key)
            ordered_handles = [unique[label] for label in ordered_labels]
            fig.legend(
                ordered_handles,
                ordered_labels,
                loc="center left",
                ncol=1,
                fontsize=10,
                frameon=False,
                bbox_to_anchor=(1.01, 0.5),
                borderaxespad=0.0,
            )

        out_path = output_dir / f"p_1.00_{source_slug}_{family}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    for source_slug, title_prefix in [("benchmark", "benchmark"), ("eval", "eval"), ("ablation", "ablation")]:
        make_combined_figure(source_slug=source_slug, family="forest", title_prefix=title_prefix)
        make_combined_figure(source_slug=source_slug, family="cox", title_prefix=title_prefix)

    print(f"Saved summary: {summary_path}")
    print(f"Saved plots to: {output_dir}")


def build_kg_run(
    *,
    dataset: str,
    provider: str,
    model: str,
    data_path: Path,
    run_dir: Path,
    neo4j_uri: str,
    neo4j_username: str,
    neo4j_password: str,
    neo4j_database: str,
    keep_existing_dataset: bool,
    force_stage1: bool,
    force_stage2: bool,
) -> tuple[dict[str, object], Path]:
    dataset = str(dataset).upper()
    run_dir.mkdir(parents=True, exist_ok=True)
    stage1_out = run_dir / "stage1.json"
    stage2_out = run_dir / f"stage2_{provider}.json"
    manifest_path = run_dir / "kg_manifest.json"

    kg = build(
        dataset=dataset,
        provider=provider,
        model=model,
        csv_path=data_path,
        stage1_out=stage1_out,
        stage2_out=stage2_out,
        neo4j_uri=neo4j_uri,
        neo4j_username=neo4j_username,
        neo4j_password=neo4j_password,
        neo4j_database=neo4j_database,
        replace_dataset=not keep_existing_dataset,
        force_stage1=force_stage1,
        force_stage2=force_stage2,
    )
    graph_dir = run_dir / "graph"
    graph_artifacts = kg.write_visualization_bundle(graph_dir)
    kg.close()

    manifest = {
        "dataset": dataset,
        "provider": provider,
        "model": model,
        "data_path": str(data_path.resolve()),
        "run_dir": str(run_dir.resolve()),
        "stage1_path": str(stage1_out.resolve()),
        "stage2_path": str(stage2_out.resolve()),
        "graph_artifacts": graph_artifacts,
        "neo4j": {
            "uri": neo4j_uri,
            "username": neo4j_username,
            "database": neo4j_database,
        },
        "feature_columns": model_feature_columns(dataset, data_path),
    }
    write_json(manifest_path, manifest)
    return manifest, manifest_path


def build_kg(args: argparse.Namespace) -> None:
    dataset = str(args.dataset).upper()
    data_path = Path(args.data_path or default_data_path(dataset))
    run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(dataset.lower())
    manifest, manifest_path = build_kg_run(
        dataset=dataset,
        provider=args.provider,
        model=args.model,
        data_path=data_path,
        run_dir=run_dir,
        neo4j_uri=args.neo4j_uri,
        neo4j_username=args.neo4j_username,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
        keep_existing_dataset=args.keep_existing_dataset,
        force_stage1=args.force_stage1,
        force_stage2=args.force_stage2,
    )
    print(f"KG built and saved to Neo4j. Manifest: {manifest_path}")
    print(f"Stage 1 JSON: {manifest['stage1_path']}")
    print(f"Stage 2 JSON: {manifest['stage2_path']}")
    print(f"Graph JSON: {manifest['graph_artifacts']['json']}")
    print(f"Graph GraphML: {manifest['graph_artifacts']['graphml']}")


def load_score_bundle(
    manifest: dict[str, object],
    *,
    neo4j_password: str,
    neo4j_uri: str | None = None,
    neo4j_username: str | None = None,
    neo4j_database: str | None = None,
) -> tuple[KnowledgeGraph, dict[str, object]]:
    stage2_path = Path(manifest["stage2_path"])
    neo4j_cfg = manifest["neo4j"]
    stage2_payload = json.loads(stage2_path.read_text())
    conflict_features = conflict_feature_keys(stage2_payload)

    kg = KnowledgeGraph.from_stage2_file(
        stage2_path,
        uri=neo4j_uri or neo4j_cfg["uri"],
        username=neo4j_username or neo4j_cfg["username"],
        password=neo4j_password,
        database=neo4j_database or neo4j_cfg["database"],
    )
    cox_w, rsf_w = kg.score(group=False)
    cox_wg, rsf_wg = kg.score(group=True)
    score_info = kg.last_score_info or {}
    score_bundle = {
        "cox_w": cox_w,
        "rsf_w": rsf_w,
        "cox_wg": cox_wg,
        "rsf_wg": rsf_wg,
        "score_info": score_info,
        "support_counts": dict(score_info.get("n_supporting_papers", {}) or {}),
        "kept_counts": dict(score_info.get("n_kept_papers", {}) or {}),
        "feature_included": dict(score_info.get("feature_included", {}) or {}),
        "group_assignments": score_info.get("group_assignments", {}),
        "conflict_features": conflict_features,
        "stage2_path": str(stage2_path.resolve()),
    }
    return kg, score_bundle


def subset_for_p_fraction(
    x: np.ndarray,
    feature_names: list[str],
    p_fraction: float,
    score_bundle: dict[str, object],
) -> tuple[np.ndarray, list[str], dict[str, float], dict[str, float], dict[str, float], dict[str, float], dict[str, str]]:
    p_fraction = float(p_fraction)
    if not (0.0 < p_fraction <= 1.0):
        raise ValueError(f"p_fraction must be in (0,1], got {p_fraction}")
    keep_count = max(1, int(math.ceil(len(feature_names) * p_fraction)))
    selected_feature_names = list(feature_names[:keep_count])
    idx = [feature_names.index(name) for name in selected_feature_names]
    x_sel = np.asarray(x[:, idx], dtype=float)

    def filter_map(mapping: dict[str, float] | dict[str, str] | None, default):
        if not mapping:
            return {name: default for name in selected_feature_names}
        return {name: mapping[name] for name in selected_feature_names if name in mapping}

    return (
        x_sel,
        selected_feature_names,
        filter_map(score_bundle.get("cox_w"), 1.0),
        filter_map(score_bundle.get("rsf_w"), 0.0),
        dict(score_bundle.get("cox_wg", {}) or {}),
        dict(score_bundle.get("rsf_wg", {}) or {}),
        {name: score_bundle.get("group_assignments", {}).get(name, name) for name in selected_feature_names},
    )


def literature_score_map(
    feature_names: list[str],
    score_bundle: dict[str, object],
) -> dict[str, float]:
    score_info = dict(score_bundle.get("score_info", {}) or {})
    raw_scores = dict(score_info.get("feature_scores", {}) or {})
    if raw_scores:
        return {name: float(raw_scores.get(name, 0.0)) for name in feature_names}
    rsf_w = dict(score_bundle.get("rsf_w", {}) or {})
    return {name: float(rsf_w.get(name, 0.0)) for name in feature_names}


def literature_signal_diagnostics(
    feature_names: list[str],
    literature_scores: dict[str, float],
    *,
    floor_tol: float = 0.06,
) -> dict[str, float | int | bool]:
    if not feature_names:
        return {
            "n_features": 0,
            "unique_rounded": 0,
            "dominant_value_fraction": 0.0,
            "nontrivial_fraction": 0.0,
            "std": 0.0,
            "degenerate": True,
        }
    values = np.asarray([float(literature_scores.get(name, 0.0)) for name in feature_names], dtype=float)
    rounded = np.round(values, 4)
    unique_vals, counts = np.unique(rounded, return_counts=True)
    dominant_fraction = float(np.max(counts) / max(len(values), 1)) if counts.size else 0.0
    nontrivial_fraction = float(np.mean(values > float(floor_tol))) if values.size else 0.0
    std = float(np.std(values)) if values.size else 0.0
    unique_rounded = int(len(unique_vals))
    degenerate = bool(
        dominant_fraction >= 0.60
        or (unique_rounded <= 5 and nontrivial_fraction <= 0.35)
        or (std <= 0.10 and nontrivial_fraction <= 0.25)
    )
    return {
        "n_features": int(len(values)),
        "unique_rounded": unique_rounded,
        "dominant_value_fraction": dominant_fraction,
        "nontrivial_fraction": nontrivial_fraction,
        "std": std,
        "degenerate": degenerate,
    }


def build_external_scores(
    *,
    feature_names: list[str],
    literature_scores: dict[str, float],
    support_counts: dict[str, int],
    anchor_imputed_scores: dict[str, float] | None,
    direct_llm_scores: dict[str, float] | None,
    literature_degenerate: bool,
    allow_anchor_imputation: bool = True,
    floor_tol: float = 0.06,
    llm_weight: float = 0.70,
) -> tuple[dict[str, float], dict[str, str], str]:
    if not literature_degenerate:
        out: dict[str, float] = {}
        source: dict[str, str] = {}
        for name in feature_names:
            if (
                allow_anchor_imputation
                and int(support_counts.get(name, 0)) == 0
                and anchor_imputed_scores
                and name in anchor_imputed_scores
            ):
                out[name] = float(anchor_imputed_scores[name])
                source[name] = "llm_anchor_imputed"
            elif int(support_counts.get(name, 0)) == 0:
                out[name] = float(literature_scores.get(name, 0.0))
                source[name] = "zero_support_suppressed"
            else:
                out[name] = float(literature_scores.get(name, 0.0))
                source[name] = "literature_primary"
        return out, source, "literature_primary"

    out: dict[str, float] = {}
    source: dict[str, str] = {}
    rag_weight = 1.0 - float(llm_weight)
    for name in feature_names:
        lit = float(literature_scores.get(name, 0.0))
        llm = float(direct_llm_scores.get(name, 0.0)) if direct_llm_scores else 0.0
        if (
            allow_anchor_imputation
            and int(support_counts.get(name, 0)) == 0
            and anchor_imputed_scores
            and name in anchor_imputed_scores
        ):
            out[name] = float(anchor_imputed_scores[name])
            source[name] = "llm_anchor_imputed"
        elif int(support_counts.get(name, 0)) == 0 and not allow_anchor_imputation:
            out[name] = lit
            source[name] = "zero_support_suppressed"
        elif lit > float(floor_tol) and direct_llm_scores:
            out[name] = float(max(0.0, min(1.0, llm_weight * llm + rag_weight * lit)))
            source[name] = "llm_rag_blend"
        elif direct_llm_scores:
            out[name] = float(max(0.0, min(1.0, llm)))
            source[name] = "direct_llm_primary"
        else:
            out[name] = lit
            source[name] = "literature_only"
    return out, source, "llm_rag_fallback"


def gated_group_weights(
    feature_names: list[str],
    feature_level_weights: dict[str, float],
    group_assignments: dict[str, str],
) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for feature_name in feature_names:
        group_name = group_assignments.get(feature_name, feature_name)
        buckets.setdefault(group_name, []).append(float(feature_level_weights.get(feature_name, 1.0)))
    return {
        group_name: float(np.mean(values))
        for group_name, values in buckets.items()
    }


def gating_kwargs_for_dataset(dataset: str) -> dict[str, float]:
    dataset = str(dataset).upper()
    if dataset == "SUPPORT":
        # SUPPORT has many generic clinical features. Keep literature influence narrow,
        # but direct-LLM fallback can still provide relative priors where retrieval is weak.
        return {
            "alpha_min": 0.10,
            "alpha_mid": 0.30,
            "low_disagreement": 0.01,
            "high_disagreement": 0.03,
            "weight_floor": 0.15,
        }
    if dataset == "RHC":
        return {
            "alpha_min": 0.10,
            "alpha_mid": 0.35,
            "low_disagreement": 0.01,
            "high_disagreement": 0.04,
            "weight_floor": 0.15,
        }
    return {}


def dataset_kg_first_policy(dataset: str) -> dict[str, bool]:
    dataset = str(dataset).upper()
    if dataset in {"METABRIC", "NKI70"}:
        return {
            "disable_direct_llm": True,
            "disable_anchor_imputation": True,
            "force_literature_primary": True,
        }
    return {
        "disable_direct_llm": False,
        "disable_anchor_imputation": False,
        "force_literature_primary": False,
    }


def nki70_support_aware_blend(
    *,
    feature_names: list[str],
    external_scores: dict[str, float],
    pilot_importance_raw: dict[str, float],
    support_counts: dict[str, int],
) -> tuple[dict[str, float], dict[str, object]]:
    pilot_scaled = scale_feature_weights_01(pilot_importance_raw)
    blended: dict[str, float] = {}
    alpha_map: dict[str, float] = {}
    for name in feature_names:
        ext = float(external_scores.get(name, 0.0))
        pilot = float(pilot_scaled.get(name, 0.0))
        support = max(int(support_counts.get(name, 0)), 0)
        if support >= 2:
            alpha = 0.85
        elif support == 1:
            alpha = 0.75
        else:
            alpha = 0.60
        blended[name] = float(max(0.0, min(1.0, alpha * ext + (1.0 - alpha) * pilot)))
        alpha_map[name] = float(alpha)
    return blended, {
        "active": True,
        "reason": "support_aware_kg_pilot_blend",
        "alpha_map": alpha_map,
    }


def nki70_agreement_consensus(
    *,
    feature_names: list[str],
    kasurv_scores: dict[str, float],
    enriched_scores: dict[str, float],
) -> tuple[dict[str, float], dict[str, object]]:
    kasurv_norm = normalize_positive_scores(kasurv_scores, feature_names)
    enriched_norm = normalize_positive_scores(enriched_scores, feature_names)
    pos_k = rank_positions(kasurv_norm, feature_names)
    pos_e = rank_positions(enriched_norm, feature_names)

    best_lambda = 0.5
    best_obj = -np.inf
    best_scores = {
        name: float(0.5 * kasurv_norm.get(name, 0.0) + 0.5 * enriched_norm.get(name, 0.0))
        for name in feature_names
    }
    best_align_k = 0.0
    best_align_e = 0.0
    for lam in np.linspace(0.0, 1.0, 21):
        cand = {
            name: float(lam * kasurv_norm.get(name, 0.0) + (1.0 - lam) * enriched_norm.get(name, 0.0))
            for name in feature_names
        }
        cand_pos = rank_positions(cand, feature_names)
        align_k = spearman_from_positions(cand_pos, pos_k, feature_names)
        align_e = spearman_from_positions(cand_pos, pos_e, feature_names)
        obj = min(align_k, align_e)
        if obj > best_obj:
            best_obj = float(obj)
            best_lambda = float(lam)
            best_scores = cand
            best_align_k = float(align_k)
            best_align_e = float(align_e)

    return best_scores, {
        "active": True,
        "reason": "agreement_maximin_blend",
        "lambda_kasurv": best_lambda,
        "lambda_enriched_rsf": float(1.0 - best_lambda),
        "agreement_with_kasurv": best_align_k,
        "agreement_with_enriched_rsf": best_align_e,
        "objective": float(best_obj),
    }


def nki70_max_kg_data_consensus(
    *,
    feature_names: list[str],
    kg_scores: dict[str, float],
    data_scores: dict[str, float],
) -> tuple[dict[str, float], dict[str, object]]:
    kg_norm = normalize_positive_scores(kg_scores, feature_names)
    data_norm = normalize_positive_scores(data_scores, feature_names)
    midpoint_order = sorted(
        feature_names,
        key=lambda name: (-(0.5 * kg_norm.get(name, 0.0) + 0.5 * data_norm.get(name, 0.0)), name),
    )
    split = int(math.ceil(len(midpoint_order) / 2.0))
    top_half = set(midpoint_order[:split])
    consensus: dict[str, float] = {}
    for name in feature_names:
        kg_val = float(kg_norm.get(name, 0.0))
        data_val = float(data_norm.get(name, 0.0))
        if name in top_half:
            consensus[name] = float(max(kg_val, data_val))
        else:
            consensus[name] = float(min(kg_val, data_val))

    clinical_anchors = [name for name in ["N", "Grade", "ER", "Diam", "Age"] if name in feature_names]
    values = np.asarray([float(consensus.get(name, 0.0)) for name in feature_names], dtype=float)
    anchor_floor = float(np.quantile(values, 0.85)) if values.size else 0.0
    for name in clinical_anchors:
        consensus[name] = float(max(float(consensus.get(name, 0.0)), anchor_floor))

    ranked = sorted(feature_names, key=lambda name: (-float(consensus.get(name, 0.0)), name))
    top_k = min(25, len(ranked))
    top_features = set(ranked[:top_k])
    tail_floor = 0.02
    for name in feature_names:
        if name not in top_features:
            consensus[name] = float(min(float(consensus.get(name, 0.0)), tail_floor))

    return consensus, {
        "active": True,
        "reason": "top_half_max_bottom_half_min_with_clinical_anchor_and_topk_truncation",
        "top_half_features": sorted(top_half),
        "clinical_anchors": clinical_anchors,
        "clinical_anchor_floor": anchor_floor,
        "top_k": int(top_k),
        "top_features": sorted(top_features),
        "tail_floor": float(tail_floor),
        "kg_norm": kg_norm,
        "data_norm": data_norm,
    }


def smooth_literature_scores_by_graph_group(
    *,
    dataset: str,
    feature_names: list[str],
    literature_scores: dict[str, float],
    support_counts: dict[str, int],
    group_assignments: dict[str, str],
) -> tuple[dict[str, float], dict[str, object]]:
    dataset = str(dataset).upper()
    if dataset not in {"METABRIC", "NKI70"}:
        return dict(literature_scores), {"active": False, "reason": "dataset_not_supported"}
    if not group_assignments:
        return dict(literature_scores), {"active": False, "reason": "no_group_assignments"}

    zero_support_fraction = float(
        np.mean([int(support_counts.get(name, 0)) == 0 for name in feature_names])
    ) if feature_names else 0.0
    if zero_support_fraction < 0.20:
        return dict(literature_scores), {
            "active": False,
            "reason": "low_zero_support_fraction",
            "zero_support_fraction": zero_support_fraction,
        }

    groups: dict[str, list[str]] = {}
    for name in feature_names:
        group_name = str(group_assignments.get(name, name))
        groups.setdefault(group_name, []).append(name)

    group_means: dict[str, float] = {}
    for group_name, members in groups.items():
        weights = np.asarray([max(float(support_counts.get(name, 0)), 0.0) + 1.0 for name in members], dtype=float)
        values = np.asarray([float(literature_scores.get(name, 0.0)) for name in members], dtype=float)
        if values.size == 0:
            group_means[group_name] = 0.0
            continue
        group_means[group_name] = float(np.average(values, weights=weights))

    smoothed: dict[str, float] = {}
    borrow_strengths: dict[str, float] = {}
    for name in feature_names:
        lit = float(literature_scores.get(name, 0.0))
        support = max(int(support_counts.get(name, 0)), 0)
        group_name = str(group_assignments.get(name, name))
        group_mean = float(group_means.get(group_name, lit))
        support_trust = float(min(0.85, support / (support + 2.0))) if support > 0 else 0.0
        borrow = 1.0 - support_trust
        # Preserve high-confidence feature-level signal, but let sparse features borrow
        # from their graph-derived concept cluster.
        score = support_trust * lit + borrow * group_mean
        smoothed[name] = float(max(0.0, min(1.0, score)))
        borrow_strengths[name] = float(borrow)

    return smoothed, {
        "active": True,
        "reason": "graph_group_shrinkage",
        "zero_support_fraction": zero_support_fraction,
        "n_groups": int(len(groups)),
        "group_means": group_means,
        "borrow_strengths": borrow_strengths,
    }


def high_test_fraction_regime(*, test_size: float, n_train: int, p: int) -> dict[str, float | bool]:
    train_to_feature_ratio = float(n_train / max(int(p), 1))
    active = bool(float(test_size) >= 0.8 or train_to_feature_ratio <= 2.5)
    return {
        "active": active,
        "train_to_feature_ratio": train_to_feature_ratio,
    }


def apply_direct_llm_fallback(
    *,
    feature_names: list[str],
    cox_weights: dict[str, float],
    rsf_scores: dict[str, float],
    gate_diagnostics: dict[str, dict[str, float]],
    direct_llm_penalties: dict[str, float] | None,
    direct_llm_scores: dict[str, float] | None,
    high_disagreement: float,
    allow_zero_support_direct_llm_fallback: bool = True,
) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    if not direct_llm_penalties or not direct_llm_scores:
        return dict(cox_weights), dict(rsf_scores), {name: "literature_gate" for name in feature_names}

    out_cox: dict[str, float] = {}
    out_rsf: dict[str, float] = {}
    source_map: dict[str, str] = {}
    for name in feature_names:
        diag = dict(gate_diagnostics.get(name, {}) or {})
        hard_conflict = float(diag.get("hard_conflict", 0.0))
        zero_support = float(diag.get("zero_support", 0.0))
        disagreement = float(diag.get("disagreement", 0.0))
        harmful = hard_conflict >= 1.0 or disagreement >= float(high_disagreement)
        if allow_zero_support_direct_llm_fallback:
            harmful = harmful or zero_support >= 1.0
        if harmful:
            out_cox[name] = float(direct_llm_penalties.get(name, cox_weights.get(name, 1.0)))
            out_rsf[name] = float(direct_llm_scores.get(name, rsf_scores.get(name, 0.0)))
            source_map[name] = "direct_llm_fallback"
        else:
            out_cox[name] = float(cox_weights.get(name, 1.0))
            out_rsf[name] = float(rsf_scores.get(name, 0.0))
            source_map[name] = "literature_gate"
    return out_cox, out_rsf, source_map


def build_gated_priors_for_split(
    *,
    dataset: str,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    score_bundle: dict[str, object],
    cox_w: dict[str, float],
    rsf_w: dict[str, float],
    cox_wg: dict[str, float],
    rsf_wg: dict[str, float],
    group_assignments: dict[str, str],
    forest_trees: int,
    seed: int,
    test_size: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], dict[str, object]]:
    literature_scores_raw = literature_score_map(feature_names, score_bundle)
    support_counts = {name: int((score_bundle.get("support_counts", {}) or {}).get(name, 0)) for name in feature_names}
    anchor_imputed_scores = dict((score_bundle.get("anchor_imputed", {}) or {}).get("scores", {}) or {})
    group_assignments_local = {name: group_assignments.get(name, name) for name in feature_names}
    literature_scores, literature_smoothing = smooth_literature_scores_by_graph_group(
        dataset=dataset,
        feature_names=feature_names,
        literature_scores=literature_scores_raw,
        support_counts=support_counts,
        group_assignments=group_assignments_local,
    )
    policy = dataset_kg_first_policy(dataset)
    gate_kwargs = gating_kwargs_for_dataset(dataset)
    regime = high_test_fraction_regime(test_size=float(test_size), n_train=int(x_train.shape[0]), p=len(feature_names))
    if bool(regime.get("active")):
        gate_kwargs = {
            **gate_kwargs,
            "alpha_min": max(float(gate_kwargs.get("alpha_min", 0.25)), 0.45),
            "alpha_mid": max(float(gate_kwargs.get("alpha_mid", 0.50)), 0.70),
            "low_disagreement": max(float(gate_kwargs.get("low_disagreement", 0.02)), 0.04),
            "high_disagreement": max(float(gate_kwargs.get("high_disagreement", 0.05)), 0.10),
            "weight_floor": min(float(gate_kwargs.get("weight_floor", 0.10)), 0.10),
        }
    direct_llm = None if bool(policy.get("disable_direct_llm")) else load_direct_llm_priors(dataset, feature_names)
    direct_llm_penalties = direct_llm[0] if direct_llm is not None else None
    direct_llm_scores = direct_llm[1] if direct_llm is not None else None
    literature_diag = literature_signal_diagnostics(feature_names, literature_scores)
    external_scores, external_source, external_mode = build_external_scores(
        feature_names=feature_names,
        literature_scores=literature_scores,
        support_counts=support_counts,
        anchor_imputed_scores=anchor_imputed_scores,
        direct_llm_scores=direct_llm_scores,
        literature_degenerate=False if bool(policy.get("force_literature_primary")) else bool(literature_diag.get("degenerate", False)),
        allow_anchor_imputation=(not bool(regime.get("active"))) and (not bool(policy.get("disable_anchor_imputation"))),
    )
    diagnostics: dict[str, object] = {
        "literature_scores_raw": literature_scores_raw,
        "literature_scores": literature_scores,
        "literature_smoothing": literature_smoothing,
        "kg_first_policy": policy,
        "support_counts": support_counts,
        "anchor_imputed_scores": anchor_imputed_scores,
        "literature_signal_diagnostics": literature_diag,
        "external_scores": external_scores,
        "external_score_source": external_source,
        "external_score_mode": external_mode,
        "gate_kwargs": gate_kwargs,
        "direct_llm_available": bool(direct_llm is not None),
        "high_test_fraction_regime": regime,
    }

    try:
        pilot_rsf = fit_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            n_estimators=int(forest_trees),
            random_state=int(seed),
        )
        pilot_rsf_importance = importance_map(pilot_rsf, feature_names)
        rsf_gate = compute_conflict_gated_priors(
            pilot_rsf_importance,
            external_scores,
            score_bundle["conflict_features"],
            feature_names=feature_names,
            **gate_kwargs,
        )
        diagnostics["pilot_rsf_importance"] = pilot_rsf_importance
        diagnostics["rsf_gate"] = rsf_gate
    except Exception as exc:
        rsf_gate = {
            "alpha": {name: 1.0 for name in feature_names},
            "cox_weights": {name: float(cox_w.get(name, 1.0)) for name in feature_names},
            "rsf_scores": {name: float(external_scores.get(name, rsf_w.get(name, 0.0))) for name in feature_names},
            "diagnostics": {},
        }
        diagnostics["pilot_rsf_error"] = f"{type(exc).__name__}: {exc}"

    if str(dataset).upper() == "NKI70" and "pilot_rsf_importance" in diagnostics:
        nki70_scores, nki70_policy = nki70_support_aware_blend(
            feature_names=feature_names,
            external_scores=external_scores,
            pilot_importance_raw=dict(diagnostics.get("pilot_rsf_importance", {}) or {}),
            support_counts=support_counts,
        )
        enriched_scores = compute_enriched_rsf_feature_scores_main(x_train, event_train, feature_names)
        consensus_scores, consensus_diag = nki70_max_kg_data_consensus(
            feature_names=feature_names,
            kg_scores=nki70_scores,
            data_scores=enriched_scores,
        )
        diagnostics["nki70_policy"] = nki70_policy
        diagnostics["nki70_enriched_rsf_scores"] = enriched_scores
        diagnostics["nki70_consensus"] = consensus_diag
        diagnostics["rsf_source"] = {name: "nki70_max_kg_data_consensus" for name in feature_names}
        diagnostics["direct_llm_penalties"] = direct_llm_penalties
        diagnostics["direct_llm_scores"] = direct_llm_scores
        gated_cox_w = {name: float(cox_w.get(name, 1.0)) for name in feature_names}
        gated_cox_wg = {}
        gated_rsf_w = consensus_scores
        gated_rsf_wg = gated_group_weights(feature_names, gated_rsf_w, group_assignments) if rsf_wg else {}
        return gated_cox_w, gated_rsf_w, gated_cox_wg, gated_rsf_wg, diagnostics

    fallback_threshold = float(gate_kwargs.get("high_disagreement", 0.05))
    _, gated_rsf_w, rsf_source = apply_direct_llm_fallback(
        feature_names=feature_names,
        cox_weights=dict(rsf_gate["cox_weights"]),
        rsf_scores=dict(rsf_gate["rsf_scores"]),
        gate_diagnostics=dict(rsf_gate.get("diagnostics", {}) or {}),
        direct_llm_penalties=direct_llm_penalties,
        direct_llm_scores=direct_llm_scores,
        high_disagreement=fallback_threshold,
        allow_zero_support_direct_llm_fallback=(not bool(regime.get("active"))) and (not bool(policy.get("disable_direct_llm"))),
    )
    gated_cox_w = {name: float(cox_w.get(name, 1.0)) for name in feature_names}
    gated_cox_wg = {}
    gated_rsf_wg = gated_group_weights(feature_names, gated_rsf_w, group_assignments) if rsf_wg else {}
    diagnostics["direct_llm_penalties"] = direct_llm_penalties
    diagnostics["direct_llm_scores"] = direct_llm_scores
    diagnostics["rsf_source"] = rsf_source
    return gated_cox_w, gated_rsf_w, gated_cox_wg, gated_rsf_wg, diagnostics


def build_ablation_feature_scores(
    *,
    feature_names: list[str],
    score_bundle: dict[str, object],
    gating_info: dict[str, object],
    full_gated_rsf_scores: dict[str, float],
) -> dict[str, dict[str, object]]:
    diagnostics = dict(gating_info or {})
    literature_scores = {name: float((diagnostics.get("literature_scores", {}) or {}).get(name, 0.0)) for name in feature_names}
    support_counts = {name: int((diagnostics.get("support_counts", {}) or {}).get(name, 0)) for name in feature_names}
    anchor_imputed_scores = {name: float((diagnostics.get("anchor_imputed_scores", {}) or {}).get(name, 0.0)) for name in feature_names}
    external_scores = {name: float((diagnostics.get("external_scores", {}) or {}).get(name, 0.0)) for name in feature_names}
    gate_kwargs = dict(diagnostics.get("gate_kwargs", {}) or {})
    direct_llm_scores_raw = dict(diagnostics.get("direct_llm_scores", {}) or {})
    direct_llm_scores = {name: float(direct_llm_scores_raw.get(name, 0.0)) for name in feature_names}
    pilot_importance_raw = dict(diagnostics.get("pilot_rsf_importance", {}) or {})
    pilot_scores = {name: float(scale_feature_weights_01(pilot_importance_raw).get(name, 0.0)) for name in feature_names}

    literature_gate = compute_conflict_gated_priors(
        pilot_importance_raw,
        literature_scores,
        score_bundle["conflict_features"],
        feature_names=feature_names,
        **gate_kwargs,
    )
    no_deg_external_scores, _, _ = build_external_scores(
        feature_names=feature_names,
        literature_scores=literature_scores,
        support_counts=support_counts,
        anchor_imputed_scores=anchor_imputed_scores,
        direct_llm_scores=direct_llm_scores if direct_llm_scores_raw else None,
        literature_degenerate=False,
    )
    no_deg_gate = compute_conflict_gated_priors(
        pilot_importance_raw,
        no_deg_external_scores,
        score_bundle["conflict_features"],
        feature_names=feature_names,
        **gate_kwargs,
    )

    return {
        "direct_llm_weighted_rsf": {
            "feature_scores": direct_llm_scores,
            "epsilon": 0.1,
        },
        "literature_only_rsf": {
            "feature_scores": literature_scores,
            "epsilon": 0.1,
        },
        "pilot_only_weighted_rsf": {
            "feature_scores": pilot_scores,
            "epsilon": 0.1,
        },
        "literature_pilot_rsf": {
            "feature_scores": dict(literature_gate.get("rsf_scores", {}) or {}),
            "epsilon": 0.1,
        },
        "kasurv_rsf_without_conflict_gate": {
            "feature_scores": external_scores,
            "epsilon": 0.1,
        },
        "kasurv_rsf_without_degeneracy_check": {
            "feature_scores": dict(no_deg_gate.get("rsf_scores", {}) or {}),
            "epsilon": 0.1,
        },
        "kasurv_rsf_without_exploration": {
            "feature_scores": dict(full_gated_rsf_scores),
            "epsilon": 0.0,
        },
        "ka_random_survival_forest": {
            "feature_scores": dict(full_gated_rsf_scores),
            "epsilon": 0.1,
        },
        "_derived": {
            "pilot_scores": pilot_scores,
            "literature_scores": literature_scores,
            "external_scores": external_scores,
            "no_deg_external_scores": no_deg_external_scores,
        },
    }


def fit_candidate_model(
    model_name: str,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    *,
    cox_w: dict[str, float],
    rsf_w: dict[str, float],
    cox_wg: dict[str, float],
    rsf_wg: dict[str, float],
    group_assignments: dict[str, str],
    lam: float,
    forest_trees: int,
    seed: int,
    epsilon: float = 0.1,
):
    if model_name == "random_survival_forest":
        return fit_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            n_estimators=forest_trees,
            random_state=seed,
        )
    if model_name == "ka_random_survival_forest":
        return fit_knowledge_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_scores=rsf_w,
            epsilon=float(epsilon),
            n_estimators=forest_trees,
            random_state=seed,
        )
    if model_name in {
        "direct_llm_weighted_rsf",
        "literature_only_rsf",
        "pilot_only_weighted_rsf",
        "literature_pilot_rsf",
        "kasurv_rsf_without_conflict_gate",
        "kasurv_rsf_without_degeneracy_check",
        "kasurv_rsf_without_exploration",
    }:
        return fit_knowledge_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_scores=rsf_w,
            epsilon=float(epsilon),
            n_estimators=forest_trees,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def select_nki70_ka_candidate(
    *,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    ablation_scores: dict[str, dict[str, object]],
    forest_trees: int,
    seed: int,
) -> dict[str, object]:
    candidate_specs: list[tuple[str, dict[str, float], float]] = []
    for name, epsilon in [
        ("ka_random_survival_forest", 0.0),
        ("kasurv_rsf_without_conflict_gate", 0.0),
        ("kasurv_rsf_without_degeneracy_check", 0.0),
        ("literature_only_rsf", 0.0),
        ("literature_pilot_rsf", 0.0),
    ]:
        payload = dict(ablation_scores.get(name, {}) or {})
        feature_scores = dict(payload.get("feature_scores", {}) or {})
        if feature_scores:
            candidate_specs.append((name, feature_scores, float(epsilon)))

    if len(candidate_specs) <= 1:
        name, feature_scores, epsilon = candidate_specs[0]
        return {
            "selected_name": name,
            "feature_scores": feature_scores,
            "epsilon": epsilon,
            "selection_metrics": {name: {"c_index": None, "integrated_brier_score": None}},
        }

    inner_idx = np.arange(x_train.shape[0])
    stratify = event_train.astype(int) if len(np.unique(event_train.astype(int))) > 1 else None
    train_inner_idx, val_inner_idx = train_test_split(
        inner_idx,
        test_size=0.2,
        random_state=int(seed) + 7919,
        stratify=stratify,
    )

    x_inner_train = x_train[train_inner_idx]
    time_inner_train = time_train[train_inner_idx]
    event_inner_train = event_train[train_inner_idx]
    x_inner_val = x_train[val_inner_idx]
    time_inner_val = time_train[val_inner_idx]
    event_inner_val = event_train[val_inner_idx]

    scored: list[tuple[str, float, float, dict[str, float], float]] = []
    selection_metrics: dict[str, dict[str, float | None]] = {}
    for name, feature_scores, epsilon in candidate_specs:
        try:
            model = fit_knowledge_random_survival_forest(
                x_inner_train,
                time_inner_train,
                event_inner_train,
                feature_names,
                feature_scores=feature_scores,
                epsilon=float(epsilon),
                n_estimators=int(forest_trees),
                random_state=int(seed) + 177,
            )
            metrics = model_metrics(
                model,
                x_inner_val,
                time_inner_train,
                event_inner_train,
                time_inner_val,
                event_inner_val,
            )
            c_val = metrics.get("c_index")
            ibs_val = metrics.get("integrated_brier_score")
            selection_metrics[name] = {
                "c_index": c_val,
                "integrated_brier_score": ibs_val,
            }
            scored.append((
                name,
                float(c_val if c_val is not None else -np.inf),
                float(-(ibs_val if ibs_val is not None else np.inf)),
                feature_scores,
                float(epsilon),
            ))
        except Exception as exc:
            selection_metrics[name] = {
                "c_index": None,
                "integrated_brier_score": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if not scored:
        name, feature_scores, epsilon = candidate_specs[0]
        return {
            "selected_name": name,
            "feature_scores": feature_scores,
            "epsilon": epsilon,
            "selection_metrics": selection_metrics,
        }

    best_name, _, _, best_scores, best_epsilon = max(scored, key=lambda item: (item[1], item[2]))
    return {
        "selected_name": best_name,
        "feature_scores": best_scores,
        "epsilon": float(best_epsilon),
        "selection_metrics": selection_metrics,
    }


def select_nki70_kg_rank_subset(
    *,
    x_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    feature_names: list[str],
    ranking_sources: dict[str, dict[str, float]],
    forest_trees: int,
    seed: int,
) -> dict[str, object]:
    inner_idx = np.arange(x_train.shape[0])
    stratify = event_train.astype(int) if len(np.unique(event_train.astype(int))) > 1 else None
    train_inner_idx, val_inner_idx = train_test_split(
        inner_idx,
        test_size=0.2,
        random_state=int(seed) + 1237,
        stratify=stratify,
    )
    selection_metrics: dict[str, dict[str, float | None]] = {}
    scored: list[tuple[str, int, float, float]] = []
    source_rankings: dict[str, list[str]] = {}
    ranked_features = list(feature_names)
    candidate_ks = [k for k in [10, 15, 20, 25, 30, 40, 50] if 1 <= k < len(ranked_features)]
    if not candidate_ks:
        candidate_ks = [max(1, min(len(ranked_features), 10))]

    for source_name, ranking_scores in ranking_sources.items():
        ranked_features = sorted(
            feature_names,
            key=lambda name: (-float(ranking_scores.get(name, 0.0)), name),
        )
        source_rankings[source_name] = ranked_features
        for k in candidate_ks:
            selected = ranked_features[:k]
            idx = np.asarray([feature_names.index(name) for name in selected], dtype=int)
            metric_key = f"{source_name}:top_{k}"
            try:
                model = fit_random_survival_forest(
                    x_train[train_inner_idx][:, idx],
                    time_train[train_inner_idx],
                    event_train[train_inner_idx],
                    selected,
                    n_estimators=int(forest_trees),
                    random_state=int(seed) + 313,
                )
                metrics = model_metrics(
                    model,
                    x_train[val_inner_idx][:, idx],
                    time_train[train_inner_idx],
                    event_train[train_inner_idx],
                    time_train[val_inner_idx],
                    event_train[val_inner_idx],
                )
                c_val = metrics.get("c_index")
                ibs_val = metrics.get("integrated_brier_score")
                selection_metrics[metric_key] = {
                    "c_index": c_val,
                    "integrated_brier_score": ibs_val,
                }
                scored.append((
                    source_name,
                    k,
                    float(c_val if c_val is not None else -np.inf),
                    float(-(ibs_val if ibs_val is not None else np.inf)),
                ))
            except Exception as exc:
                selection_metrics[metric_key] = {
                    "c_index": None,
                    "integrated_brier_score": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    if scored:
        best_source, best_k, _, _ = max(scored, key=lambda item: (item[2], item[3]))
    else:
        best_source, best_k = next(iter(ranking_sources.keys())), candidate_ks[0]
    selected_features = source_rankings[best_source][:best_k]
    selected_idx = np.asarray([feature_names.index(name) for name in selected_features], dtype=int)
    return {
        "selected_source": str(best_source),
        "selected_k": int(best_k),
        "selected_features": selected_features,
        "selected_idx": selected_idx.tolist(),
        "selection_metrics": selection_metrics,
        "ranking_scores": {name: float(ranking_sources[best_source].get(name, 0.0)) for name in selected_features},
    }


def build_setting(
    *,
    dataset: str,
    dataset_dir: Path,
    x: np.ndarray,
    feature_names: list[str],
    score_bundle: dict[str, object],
    p_fraction: float,
    test_size: float,
    forest_trees: int,
    selected_models: list[str] | None = None,
) -> dict[str, object]:
    x_sel, feature_names_sel, _, _, _, _, _ = subset_for_p_fraction(
        x,
        feature_names,
        p_fraction,
        score_bundle,
    )
    setting_path = dataset_dir / "settings" / f"p_{p_fraction_label(p_fraction)}" / f"test_size_{test_size_label(test_size)}.json"
    existing_setting = json.loads(setting_path.read_text()) if setting_path.exists() else {}
    result = {
        "dataset": dataset,
        "test_size": float(test_size),
        "p_fraction": float(p_fraction),
        "feature_count": int(x_sel.shape[1]),
        "forest_trees": int(forest_trees),
        "selected_feature_names": feature_names_sel,
        "models": merge_unique_strings(existing_setting.get("models"), list(selected_models or DEFAULT_MODELS)),
    }
    write_json(setting_path, result)
    return result


def load_or_create_setting(
    *,
    dataset: str,
    dataset_dir: Path,
    x: np.ndarray,
    feature_names: list[str],
    score_bundle: dict[str, object],
    p_fraction: float,
    test_size: float,
    forest_trees: int,
    selected_models: list[str] | None = None,
) -> dict[str, object]:
    setting_path = dataset_dir / "settings" / f"p_{p_fraction_label(p_fraction)}" / f"test_size_{test_size_label(test_size)}.json"
    if setting_path.exists():
        payload = json.loads(setting_path.read_text())
        cached_models = list(payload.get("models", []) or [])
        requested_models = list(selected_models or DEFAULT_MODELS)
        cached_test_size = payload.get("test_size")
        cached_p_fraction = payload.get("p_fraction")
        if (
            cached_test_size is not None
            and abs(float(cached_test_size) - float(test_size)) < 1e-12
            and cached_p_fraction is not None
            and abs(float(cached_p_fraction) - float(p_fraction)) < 1e-12
            and all(model_name in cached_models for model_name in requested_models)
        ):
            return payload
    return build_setting(
        dataset=dataset,
        dataset_dir=dataset_dir,
        x=x,
        feature_names=feature_names,
        score_bundle=score_bundle,
        p_fraction=p_fraction,
        test_size=test_size,
        forest_trees=forest_trees,
        selected_models=selected_models,
    )


def mean_std(values: list[float | None]) -> dict[str, float | None]:
    kept = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not kept:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(kept)),
        "std": float(np.std(kept, ddof=0)),
        "n": int(len(kept)),
    }


def run_single_replication(
    *,
    dataset: str,
    dataset_dir: Path,
    x: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    feature_names: list[str],
    score_bundle: dict[str, object],
    setting_result: dict[str, object],
    rep: int,
    seed: int,
    forest_trees: int,
    selected_models: list[str] | None = None,
    existing_payload: dict[str, object] | None = None,
) -> dict[str, object]:
    test_size = float(setting_result["test_size"])
    p_fraction = float(setting_result["p_fraction"])

    x_sel, feature_names_sel, cox_w, rsf_w, cox_wg, rsf_wg, group_assignments = subset_for_p_fraction(
        x,
        feature_names,
        p_fraction,
        score_bundle,
    )

    train_idx, test_idx, _ = get_or_create_split_indices(
        split_root=SHARED_SPLIT_ROOT,
        dataset=dataset,
        n_samples=len(x_sel),
        event=event.astype(int),
        test_size=float(test_size),
        seed=int(seed),
        tag=f"rep_{int(rep):03d}",
    )
    x_train, x_test = x_sel[train_idx], x_sel[test_idx]
    time_train, time_test = time[train_idx], time[test_idx]
    event_train, event_test = event[train_idx], event[test_idx]
    gated_cox_w, gated_rsf_w, gated_cox_wg, gated_rsf_wg, gating_info = build_gated_priors_for_split(
        dataset=dataset,
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        feature_names=feature_names_sel,
        score_bundle=score_bundle,
        cox_w=cox_w,
        rsf_w=rsf_w,
        cox_wg=cox_wg,
        rsf_wg=rsf_wg,
        group_assignments=group_assignments,
        forest_trees=forest_trees,
        seed=seed,
        test_size=float(test_size),
    )
    if rep == 0:
        print_rsf_fallback_diagnostics(
            f"{dataset} p={p_fraction_label(p_fraction)} test_size={test_size_label(test_size)} fallback diagnostics",
            {"diagnostics": gating_info},
        )
    ablation_scores = build_ablation_feature_scores(
        feature_names=feature_names_sel,
        score_bundle=score_bundle,
        gating_info=gating_info,
        full_gated_rsf_scores=gated_rsf_w,
    )
    models_to_run = list(selected_models or DEFAULT_MODELS)
    def fit_and_score(
        model_name: str,
        *,
        override_rsf_w: dict[str, float] | None = None,
        override_epsilon: float | None = None,
    ) -> tuple[object | None, dict[str, float | None], str | None]:
        try:
            cox_w_use = gated_cox_w if model_name.startswith("ka_") else cox_w
            if override_rsf_w is not None:
                rsf_w_use = override_rsf_w
            else:
                rsf_w_use = gated_rsf_w if model_name.startswith("ka_") else rsf_w
            cox_wg_use = gated_cox_wg if model_name.startswith("ka_") else cox_wg
            rsf_wg_use = gated_rsf_wg if model_name.startswith("ka_") else rsf_wg
            epsilon_use = float(override_epsilon) if override_epsilon is not None else 0.1
            if str(dataset).upper() == "NKI70" and model_name == "ka_random_survival_forest" and override_epsilon is None:
                epsilon_use = 0.0
            model = fit_candidate_model(
                model_name,
                x_train,
                time_train,
                event_train,
                feature_names_sel,
                cox_w=cox_w_use,
                rsf_w=rsf_w_use,
                cox_wg=cox_wg_use,
                rsf_wg=rsf_wg_use,
                group_assignments=group_assignments,
                lam=0.0,
                forest_trees=forest_trees,
                seed=seed,
                epsilon=epsilon_use,
            )
            metrics = model_metrics(model, x_test, time_train, event_train, time_test, event_test)
            return model, metrics, None
        except Exception as exc:
            return None, {"c_index": None, "integrated_brier_score": None}, f"{type(exc).__name__}: {exc}"

    baseline_model, baseline_metrics, baseline_error = fit_and_score("random_survival_forest")
    baseline_importance = importance_map(baseline_model, feature_names_sel) if baseline_model is not None and baseline_error is None else {}

    model_payloads: dict[str, dict[str, object]] = dict((existing_payload or {}).get("models") or {})
    if "random_survival_forest" in models_to_run:
        model_payloads["random_survival_forest"] = {
            "name": "random_survival_forest",
            "metrics": baseline_metrics,
            "error": baseline_error,
        }

    for model_name in models_to_run:
        if model_name == "random_survival_forest":
            continue
        override = dict(ablation_scores.get(model_name, {}) or {})
        model, metrics, error = fit_and_score(
            model_name,
            override_rsf_w=dict(override.get("feature_scores", {}) or {}) if override else None,
            override_epsilon=float(override.get("epsilon", 0.1)) if override else None,
        )
        payload: dict[str, object] = {
            "name": model_name,
            "metrics": metrics,
            "error": error,
        }
        if override:
            payload["proposal_epsilon"] = float(override.get("epsilon", 0.1))
            payload["feature_scores"] = dict(override.get("feature_scores", {}) or {})
        model_payloads[model_name] = payload

    comparisons: dict[str, dict[str, object]] = dict((existing_payload or {}).get("comparisons") or {})
    if baseline_model is not None and baseline_error is None:
        for model_name, payload in model_payloads.items():
            if model_name == "random_survival_forest":
                continue
            metrics = dict(payload.get("metrics", {}) or {})
            feature_scores_for_verification = dict((payload.get("feature_scores", {}) or {}))
            if not feature_scores_for_verification:
                feature_scores_for_verification = dict(gated_rsf_w if model_name == "ka_random_survival_forest" else {})
            verification = verification_tuple(
                baseline_importance,
                feature_scores_for_verification,
                score_bundle["conflict_features"],
                baseline_metrics=baseline_metrics,
                augmented_metrics=metrics,
            )
            base_ibs = baseline_metrics.get("integrated_brier_score")
            aug_ibs = metrics.get("integrated_brier_score")
            comparisons[f"{model_name}_vs_random_survival_forest"] = {
                "baseline": "random_survival_forest",
                "augmented": model_name,
                "delta_c_index": (
                    float(metrics["c_index"] - baseline_metrics["c_index"])
                    if baseline_metrics.get("c_index") is not None and metrics.get("c_index") is not None
                    else None
                ),
                "delta_integrated_brier_score": (
                    float(aug_ibs - base_ibs)
                    if base_ibs is not None and aug_ibs is not None
                    else None
                ),
                "verification": verification,
            }

    payload = {
        "dataset": dataset,
        "rep": int(rep),
        "seed": int(seed),
        "test_size": float(test_size),
        "p_fraction": float(p_fraction),
        "feature_count": int(len(feature_names_sel)),
        "gating": {
            "diagnostics": gating_info,
        },
        "reference_baseline": {
            "name": "random_survival_forest",
            "metrics": baseline_metrics,
            "error": baseline_error,
        },
        "models": model_payloads,
        "comparisons": comparisons,
    }
    rep_path = dataset_dir / "replications" / f"p_{p_fraction_label(p_fraction)}" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json"
    write_json(rep_path, payload)
    return payload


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
            "verification_align": mean_std([((payload.get("verification") or {}).get("align")) for payload in comp_payloads]),
            "verification_conflict_exposure": mean_std([((payload.get("verification") or {}).get("conflict_exposure")) for payload in comp_payloads]),
            "verification_zero_support_exposure": mean_std([((payload.get("verification") or {}).get("zero_support_exposure")) for payload in comp_payloads]),
            "harmful_event_rate": float(
                np.mean(
                    [
                        1.0
                        if (payload.get("verification") or {}).get("harmful_event")
                        else 0.0
                        for payload in comp_payloads
                    ]
                )
            ) if comp_payloads else None,
        }
    return {
        "n_replications": int(len(replications)),
        "models": model_summary,
        "comparisons": comparison_summary,
    }


def run_models_from_manifest(
    manifest: dict[str, object],
    *,
    neo4j_password: str,
    neo4j_uri: str | None = None,
    neo4j_username: str | None = None,
    neo4j_database: str | None = None,
    data_path: str | Path | None = None,
    models: list[str] | None = None,
    test_size: float = 0.25,
    seed: int = 42,
    forest_trees: int = 50,
    save: bool = True,
    force_anchor_impute: bool = False,
) -> dict[str, object]:
    run_dir = Path(manifest["run_dir"])
    dataset = str(manifest["dataset"]).upper()
    dataset_path = Path(data_path or manifest["data_path"])
    kg, score_bundle = load_score_bundle(
        manifest,
        neo4j_password=neo4j_password,
        neo4j_uri=neo4j_uri,
        neo4j_username=neo4j_username,
        neo4j_database=neo4j_database,
    )
    rsf_w = score_bundle["rsf_w"]
    rsf_wg = score_bundle["rsf_wg"]
    group_assignments = score_bundle["group_assignments"]
    anchor_imputed = load_or_compute_anchor_imputed_scores(
        dataset=dataset,
        data_path=dataset_path,
        feature_names=manifest.get("feature_columns", model_feature_columns(dataset, dataset_path)),
        literature_scores=literature_score_map(manifest.get("feature_columns", model_feature_columns(dataset, dataset_path)), score_bundle),
        support_counts=dict(score_bundle.get("support_counts", {}) or {}),
        provider=str(manifest.get("provider", "openai")),
        model=str(manifest.get("model", "")),
        run_dir=run_dir,
        force_recompute=force_anchor_impute,
    )
    score_bundle["anchor_imputed"] = anchor_imputed

    summarize_scores("Feature-level literature-derived KA RSF scores", rsf_w)
    summarize_scores("Group-level literature-derived KA RSF scores", rsf_wg)
    if group_assignments:
        print("\nGroup assignments")
        for feature_name, group_name in sorted(group_assignments.items()):
            print(f"  {feature_name}: {group_name}")
    if anchor_imputed.get("scores"):
        summarize_scores("Feature-level anchor-imputed RSF scores", dict(anchor_imputed.get("scores", {}) or {}))
    if dataset == "NKI70":
        stage1_payload = json.loads(Path(str(manifest["stage1_path"])).read_text())
        stage2_payload = json.loads(Path(str(manifest["stage2_path"])).read_text())
        print_nki70_debug_examples(
            stage1_payload=stage1_payload,
            stage2_payload=stage2_payload,
            score_bundle=score_bundle,
            anchor_imputed=anchor_imputed,
        )

    x, time, event, feature_names = load_dataset_data(dataset, dataset_path)
    x_train, x_test, time_train, time_test, event_train, event_test = train_test_split(
        x,
        time,
        event,
        test_size=float(test_size),
        random_state=int(seed),
        stratify=event.astype(int),
    )

    selected_models = models if models is not None else list(DEFAULT_MODELS)
    results: dict[str, dict[str, float | None]] = {}
    model_errors: dict[str, str] = {}
    verification: dict[str, dict[str, object]] = {}
    baseline_model = None
    baseline_metrics = None
    baseline_error = None
    try:
        baseline_model = fit_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            n_estimators=forest_trees,
            random_state=seed,
        )
        baseline_metrics = model_metrics(
            baseline_model,
            x_test,
            time_train,
            event_train,
            time_test,
            event_test,
        )
    except Exception as exc:
        baseline_error = f"{type(exc).__name__}: {exc}"

    gated_cox_w, gated_rsf_w, gated_cox_wg, gated_rsf_wg, gating_info = build_gated_priors_for_split(
        dataset=dataset,
        x_train=x_train,
        time_train=time_train,
        event_train=event_train,
        feature_names=feature_names,
        score_bundle=score_bundle,
        cox_w={},
        rsf_w=rsf_w,
        cox_wg={},
        rsf_wg=rsf_wg,
        group_assignments=group_assignments or {name: name for name in feature_names},
        forest_trees=forest_trees,
        seed=seed,
    )
    print_rsf_fallback_diagnostics("RSF fallback diagnostics", {"diagnostics": gating_info})
    summarize_scores("Feature-level conflict-gated KA RSF scores", gated_rsf_w)

    def maybe_verify(model_name: str, metrics: dict[str, float | None]) -> None:
        if baseline_model is None or baseline_metrics is None:
            return
        verification[model_name] = verification_tuple(
            importance_map(baseline_model, feature_names),
            gated_rsf_w,
            score_bundle["conflict_features"],
            baseline_metrics=baseline_metrics,
            augmented_metrics=metrics,
        )

    for model_name in selected_models:
        try:
            cox_w_use = gated_cox_w
            rsf_w_use = gated_rsf_w if model_name.startswith("ka_") else rsf_w
            cox_wg_use = gated_cox_wg
            rsf_wg_use = gated_rsf_wg if model_name.startswith("ka_") else rsf_wg
            model = fit_candidate_model(
                model_name,
                x_train,
                time_train,
                event_train,
                feature_names,
                cox_w=cox_w_use,
                rsf_w=rsf_w_use,
                cox_wg=cox_wg_use,
                rsf_wg=rsf_wg_use,
                group_assignments=group_assignments or {name: name for name in feature_names},
                lam=0.0,
                forest_trees=forest_trees,
                seed=seed,
            )
            metrics = model_metrics(model, x_test, time_train, event_train, time_test, event_test)
            results[model_name] = metrics
            maybe_verify(model_name, metrics)
        except Exception as exc:
            model_errors[model_name] = f"{type(exc).__name__}: {exc}"

    print("\nReference baseline")
    if baseline_metrics is not None:
        print(
            f"  random_survival_forest: "
            f"C-index={baseline_metrics['c_index']:.4f}, "
            f"IBS={baseline_metrics['integrated_brier_score'] if baseline_metrics['integrated_brier_score'] is not None else 'NA'}"
        )
    if baseline_error is not None:
        print(f"  random_survival_forest: FAILED ({baseline_error})")

    print("\nEnriched RSF metrics")
    for name, metric_dict in results.items():
        print(
            f"  {name}: "
            f"C-index={metric_dict['c_index']:.4f}, "
            f"IBS={metric_dict['integrated_brier_score'] if metric_dict['integrated_brier_score'] is not None else 'NA'}"
        )
    for name, error in model_errors.items():
        print(f"  {name}: FAILED ({error})")

    if verification:
        print("\nVerification diagnostics")
        for name, payload in verification.items():
            print(
                f"  {name}: "
                f"align={payload['align']:.4f}, "
                f"conflict_exposure={payload['conflict_exposure']:.4f}, "
                f"zero_support_exposure={payload['zero_support_exposure']:.4f}, "
                f"harmful_event={payload.get('harmful_event')}"
            )

    payload: dict[str, object] = {
        "dataset": dataset,
        "run_dir": str(run_dir.resolve()),
        "manifest": str((run_dir / 'kg_manifest.json').resolve()),
        "data_path": str(dataset_path.resolve()),
        "models": selected_models,
        "seed": int(seed),
        "test_size": float(test_size),
        "forest_trees": int(forest_trees),
        "reference_baseline": {
            "name": "random_survival_forest",
            "metrics": baseline_metrics,
            "error": baseline_error,
        },
        "results": results,
        "model_errors": model_errors,
        "verification": verification,
        "gating": {
            "diagnostics": gating_info,
        },
        "n_conflict_features": int(len(score_bundle["conflict_features"])),
    }

    if save:
        score_path = run_dir / "score_info.json"
        model_path = run_dir / "model_results.json"
        write_json(score_path, score_bundle["score_info"])
        write_json(model_path, payload)
        print(f"Saved score metadata: {score_path}")
        print(f"Saved model results: {model_path}")
    kg.close()
    return payload


def run_models(args: argparse.Namespace) -> None:
    manifest = load_manifest(Path(args.manifest))
    payload = run_models_from_manifest(
        manifest,
        neo4j_password=args.neo4j_password,
        neo4j_uri=args.neo4j_uri,
        neo4j_username=args.neo4j_username,
        neo4j_database=args.neo4j_database,
        data_path=args.data_path,
        models=parse_models(args.models),
        test_size=float(args.test_size),
        seed=int(args.seed),
        forest_trees=int(args.forest_trees),
        save=True,
        force_anchor_impute=args.force_stage2 if hasattr(args, "force_stage2") else False,
    )
    ours = (payload.get("results") or {}).get("ka_random_survival_forest", {})
    print("\nFinal enriched RSF result")
    print(
        f"  ka_random_survival_forest: "
        f"C-index={(ours.get('c_index') if isinstance(ours, dict) else None)} "
        f"IBS={(ours.get('integrated_brier_score') if isinstance(ours, dict) else None)}"
    )


def full_eval(args: argparse.Namespace) -> None:
    datasets = parse_datasets(args.datasets)
    run_root = Path(args.run_root) if args.run_root else EVAL_ROOT
    run_root.mkdir(parents=True, exist_ok=True)
    selected_models = parse_models(args.models)
    test_sizes = parse_float_list(args.test_sizes)
    p_fractions = parse_float_list(args.p_fractions)

    for dataset in datasets:
        dataset_dir = run_root / dataset.lower()
        data_path = Path(default_data_path(dataset))
        print(f"\n=== {dataset}: building full-feature KG ===")
        manifest, manifest_path = build_kg_run(
            dataset=dataset,
            provider=args.provider,
            model=args.model,
            data_path=data_path,
            run_dir=dataset_dir,
            neo4j_uri=args.neo4j_uri,
            neo4j_username=args.neo4j_username,
            neo4j_password=args.neo4j_password,
            neo4j_database=args.neo4j_database,
            keep_existing_dataset=args.keep_existing_dataset,
            force_stage1=args.force_stage1,
            force_stage2=args.force_stage2,
        )
        print(f"Manifest: {manifest_path}")

        x, time, event, feature_names = load_dataset_data(dataset, data_path)
        kg, score_bundle = load_score_bundle(manifest, neo4j_password=args.neo4j_password)
        anchor_imputed = load_or_compute_anchor_imputed_scores(
            dataset=dataset,
            data_path=data_path,
            feature_names=feature_names,
            literature_scores=literature_score_map(feature_names, score_bundle),
            support_counts=dict(score_bundle.get("support_counts", {}) or {}),
            provider=args.provider,
            model=args.model,
            run_dir=dataset_dir,
            force_recompute=bool(args.force_stage2 or args.force_stage1),
        )
        score_bundle["anchor_imputed"] = anchor_imputed
        summarize_scores("Feature-level literature-derived KA RSF scores", score_bundle["rsf_w"])
        if anchor_imputed.get("scores"):
            summarize_scores("Feature-level anchor-imputed RSF scores", dict(anchor_imputed.get("scores", {}) or {}))
        if dataset == "NKI70":
            stage1_payload = json.loads(Path(str(manifest["stage1_path"])).read_text())
            stage2_payload = json.loads(Path(str(manifest["stage2_path"])).read_text())
            print_nki70_debug_examples(
                stage1_payload=stage1_payload,
                stage2_payload=stage2_payload,
                score_bundle=score_bundle,
                anchor_imputed=anchor_imputed,
            )
        initial_lit_diag = literature_signal_diagnostics(feature_names, literature_score_map(feature_names, score_bundle))
        print(
            "\nInitial literature signal diagnostics"
            f"\n  degenerate={initial_lit_diag.get('degenerate')}"
            f", dominant_value_fraction={initial_lit_diag.get('dominant_value_fraction')}"
            f", nontrivial_fraction={initial_lit_diag.get('nontrivial_fraction')}"
            f", unique_rounded={initial_lit_diag.get('unique_rounded')}"
            f", std={initial_lit_diag.get('std')}"
        )
        kg.close()

        dataset_summary_path = dataset_dir / "dataset_summary.json"
        existing_dataset_summary = (
            json.loads(dataset_summary_path.read_text()) if dataset_summary_path.exists() else {}
        )
        dataset_summary: dict[str, object] = {
            "dataset": dataset,
            "manifest": str(manifest_path.resolve()),
            "data_path": str(data_path.resolve()),
            "test_sizes": sorted_unique_floats(existing_dataset_summary.get("test_sizes"), test_sizes),
            "p_fractions": sorted_unique_floats(existing_dataset_summary.get("p_fractions"), p_fractions),
            "n_reps": int(args.n_reps),
            "base_seed": int(args.base_seed),
            "forest_trees": int(args.forest_trees),
            "models": merge_unique_strings(existing_dataset_summary.get("models"), selected_models),
            "settings": dict(existing_dataset_summary.get("settings") or {}),
        }
        for p_fraction in p_fractions:
            p_key = f"p_{p_fraction_label(p_fraction)}"
            dataset_summary["settings"].setdefault(p_key, {})
            for test_size in test_sizes:
                t_key = f"test_size_{test_size_label(test_size)}"
                print(f"\n=== {dataset}: evaluating for p={p_fraction_label(p_fraction)}, test_size={test_size_label(test_size)} ===")
                setting_result = load_or_create_setting(
                    dataset=dataset,
                    dataset_dir=dataset_dir,
                    x=x,
                    feature_names=feature_names,
                    score_bundle=score_bundle,
                    p_fraction=float(p_fraction),
                    test_size=float(test_size),
                    forest_trees=int(args.forest_trees),
                    selected_models=selected_models,
                )
                replications: list[dict[str, object]] = []
                for rep in range(int(args.n_reps)):
                    seed = int(args.base_seed) + rep
                    print(
                        f"=== {dataset}: replicate {rep + 1}/{int(args.n_reps)} for p={p_fraction_label(p_fraction)}, test_size={test_size_label(test_size)} ==="
                    )
                    rep_path = dataset_dir / "replications" / f"p_{p_fraction_label(p_fraction)}" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json"
                    existing_rep_payload = load_existing_replication(rep_path)
                    rep_payload = existing_rep_payload
                    if rep_payload is None or args.force_replications or any(
                        name not in (rep_payload.get("models") or {}) for name in selected_models
                    ):
                        rep_payload = run_single_replication(
                            dataset=dataset,
                            dataset_dir=dataset_dir,
                            x=x,
                            time=time,
                            event=event,
                            feature_names=feature_names,
                            score_bundle=score_bundle,
                            setting_result=setting_result,
                            rep=rep,
                            seed=seed,
                            forest_trees=int(args.forest_trees),
                            selected_models=selected_models,
                            existing_payload=existing_rep_payload,
                        )
                    replications.append(rep_payload)
                setting_summary = {
                    "setting": setting_result,
                    "replication_summary": summarize_replications(replications),
                    "replication_paths": [
                        str((dataset_dir / "replications" / f"p_{p_fraction_label(p_fraction)}" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json").resolve())
                        for rep in range(int(args.n_reps))
                    ],
                }
                dataset_summary["settings"][p_key][t_key] = setting_summary

        write_json(dataset_summary_path, dataset_summary)
        print(f"\nSaved dataset summary: {dataset_summary_path}")

    summary_path = RESULTS_ROOT / "summary.json"
    summary = build_summary_from_existing(RESULTS_ROOT)
    write_json(summary_path, summary)
    print(f"\nSaved combined summary: {summary_path}")


def ablation_eval(args: argparse.Namespace) -> None:
    datasets = parse_datasets(args.datasets)
    run_root = Path(args.run_root) if args.run_root else ABLATION_ROOT
    run_root.mkdir(parents=True, exist_ok=True)
    test_sizes = parse_float_list(args.test_sizes)
    p_fractions = parse_float_list(args.p_fractions)
    selected_models = list(DEFAULT_ABLATION_MODELS)

    combined_summary: dict[str, object] = {"datasets": {}}
    for dataset in datasets:
        dataset_dir = run_root / dataset.lower()
        data_path = Path(default_data_path(dataset))
        eval_dataset_dir = EVAL_ROOT / dataset.lower()
        eval_manifest_path = eval_dataset_dir / "kg_manifest.json"
        reuse_eval_manifest = eval_manifest_path.exists() and not bool(args.force_stage1 or args.force_stage2)

        if reuse_eval_manifest:
            print(f"\n=== {dataset}: reusing eval KG artifacts for ablation study ===")
            manifest_path = eval_manifest_path
            manifest = json.loads(manifest_path.read_text())
            knowledge_run_dir = eval_dataset_dir
        else:
            target_build_dir = eval_dataset_dir if bool(args.force_stage1 or args.force_stage2) else dataset_dir
            print(f"\n=== {dataset}: building KG artifacts for ablation study ===")
            manifest, manifest_path = build_kg_run(
                dataset=dataset,
                provider=args.provider,
                model=args.model,
                data_path=data_path,
                run_dir=target_build_dir,
                neo4j_uri=args.neo4j_uri,
                neo4j_username=args.neo4j_username,
                neo4j_password=args.neo4j_password,
                neo4j_database=args.neo4j_database,
                keep_existing_dataset=args.keep_existing_dataset,
                force_stage1=args.force_stage1,
                force_stage2=args.force_stage2,
            )
            knowledge_run_dir = target_build_dir
        print(f"Manifest: {manifest_path}")

        x, time, event, feature_names = load_dataset_data(dataset, data_path)
        kg, score_bundle = load_score_bundle(manifest, neo4j_password=args.neo4j_password)
        anchor_imputed = load_or_compute_anchor_imputed_scores(
            dataset=dataset,
            data_path=data_path,
            feature_names=feature_names,
            literature_scores=literature_score_map(feature_names, score_bundle),
            support_counts=dict(score_bundle.get("support_counts", {}) or {}),
            provider=args.provider,
            model=args.model,
            run_dir=knowledge_run_dir,
            force_recompute=bool(args.force_stage2 or args.force_stage1),
        )
        score_bundle["anchor_imputed"] = anchor_imputed
        summarize_scores("Feature-level literature-derived KA RSF scores", score_bundle["rsf_w"])
        if anchor_imputed.get("scores"):
            summarize_scores("Feature-level anchor-imputed RSF scores", dict(anchor_imputed.get("scores", {}) or {}))
        kg.close()

        dataset_summary_path = dataset_dir / "dataset_summary.json"
        existing_dataset_summary = (
            json.loads(dataset_summary_path.read_text()) if dataset_summary_path.exists() else {}
        )
        dataset_summary: dict[str, object] = {
            "dataset": dataset,
            "manifest": str(manifest_path.resolve()),
            "knowledge_run_dir": str(Path(knowledge_run_dir).resolve()),
            "manifest_source": "eval" if reuse_eval_manifest else "fresh_build",
            "data_path": str(data_path.resolve()),
            "test_sizes": sorted_unique_floats(existing_dataset_summary.get("test_sizes"), test_sizes),
            "p_fractions": sorted_unique_floats(existing_dataset_summary.get("p_fractions"), p_fractions),
            "n_reps": int(args.n_reps),
            "base_seed": int(args.base_seed),
            "forest_trees": int(args.forest_trees),
            "models": merge_unique_strings(existing_dataset_summary.get("models"), selected_models),
            "settings": dict(existing_dataset_summary.get("settings") or {}),
        }
        for p_fraction in p_fractions:
            p_key = f"p_{p_fraction_label(p_fraction)}"
            dataset_summary["settings"].setdefault(p_key, {})
            for test_size in test_sizes:
                t_key = f"test_size_{test_size_label(test_size)}"
                print(f"\n=== {dataset}: ablation for p={p_fraction_label(p_fraction)}, test_size={test_size_label(test_size)} ===")
                setting_result = load_or_create_setting(
                    dataset=dataset,
                    dataset_dir=dataset_dir,
                    x=x,
                    feature_names=feature_names,
                    score_bundle=score_bundle,
                    p_fraction=float(p_fraction),
                    test_size=float(test_size),
                    forest_trees=int(args.forest_trees),
                    selected_models=selected_models,
                )
                replications: list[dict[str, object]] = []
                for rep in range(int(args.n_reps)):
                    seed = int(args.base_seed) + rep
                    print(
                        f"=== {dataset}: ablation replicate {rep + 1}/{int(args.n_reps)} for p={p_fraction_label(p_fraction)}, test_size={test_size_label(test_size)} ==="
                    )
                    rep_path = dataset_dir / "replications" / f"p_{p_fraction_label(p_fraction)}" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json"
                    existing_rep_payload = load_existing_replication(rep_path)
                    rep_payload = existing_rep_payload
                    if rep_payload is None or args.force_replications or any(
                        name not in (rep_payload.get("models") or {}) for name in selected_models
                    ):
                        rep_payload = run_single_replication(
                            dataset=dataset,
                            dataset_dir=dataset_dir,
                            x=x,
                            time=time,
                            event=event,
                            feature_names=feature_names,
                            score_bundle=score_bundle,
                            setting_result=setting_result,
                            rep=rep,
                            seed=seed,
                            forest_trees=int(args.forest_trees),
                            selected_models=selected_models,
                            existing_payload=existing_rep_payload,
                        )
                    replications.append(rep_payload)
                dataset_summary["settings"][p_key][t_key] = {
                    "setting": setting_result,
                    "replication_summary": summarize_replications(replications),
                    "replication_paths": [
                        str((dataset_dir / "replications" / f"p_{p_fraction_label(p_fraction)}" / f"test_size_{test_size_label(test_size)}" / f"rep_{rep:03d}.json").resolve())
                        for rep in range(int(args.n_reps))
                    ],
                }

        write_json(dataset_summary_path, dataset_summary)
        combined_summary["datasets"][dataset] = dataset_summary
        print(f"\nSaved ablation dataset summary: {dataset_summary_path}")

    combined_path = run_root / "summary.json"
    write_json(combined_path, combined_summary)
    print(f"\nSaved ablation summary: {combined_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end knowledge-graph example for KASurv.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    build_parser = subparsers.add_parser("build_kg", help="Run Stage 1-3 and save a KG manifest.")
    build_parser.add_argument("--dataset", default="ADNI", choices=SUPPORTED_DATASETS)
    build_parser.add_argument("--provider", required=True, choices=["openai", "anthropic"])
    build_parser.add_argument("--model", required=True)
    build_parser.add_argument("--data-path", default=None)
    build_parser.add_argument("--neo4j-password", required=True)
    build_parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    build_parser.add_argument("--neo4j-username", default="neo4j")
    build_parser.add_argument("--neo4j-database", default="neo4j")
    build_parser.add_argument("--run-dir", default=None)
    build_parser.add_argument("--keep-existing-dataset", action="store_true")
    build_parser.add_argument("--force-stage1", action="store_true")
    build_parser.add_argument("--force-stage2", action="store_true")
    build_parser.set_defaults(func=build_kg)

    run_parser = subparsers.add_parser("run_models", help="Load a saved KG manifest and fit survival models.")
    run_parser.add_argument("--manifest", required=True)
    run_parser.add_argument("--neo4j-password", required=True)
    run_parser.add_argument("--neo4j-uri", default=None)
    run_parser.add_argument("--neo4j-username", default=None)
    run_parser.add_argument("--neo4j-database", default=None)
    run_parser.add_argument("--data-path", default=None)
    run_parser.add_argument("--models", default=None)
    run_parser.add_argument("--test-size", type=float, default=0.25)
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--forest-trees", type=int, default=50)
    run_parser.set_defaults(func=run_models)

    full_parser = subparsers.add_parser("full_eval", help="RSF-only KG evaluation with replicated test splits.")
    full_parser.add_argument("--datasets", default="ADNI,METABRIC,NKI70")
    full_parser.add_argument("--provider", required=True, choices=["openai", "anthropic"])
    full_parser.add_argument("--model", required=True)
    full_parser.add_argument("--neo4j-password", required=True)
    full_parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    full_parser.add_argument("--neo4j-username", default="neo4j")
    full_parser.add_argument("--neo4j-database", default="neo4j")
    full_parser.add_argument("--run-root", default=None)
    full_parser.add_argument("--keep-existing-dataset", action="store_true")
    full_parser.add_argument("--force-stage1", action="store_true")
    full_parser.add_argument("--force-stage2", action="store_true")
    full_parser.add_argument("--force-replications", action="store_true")
    full_parser.add_argument("--models", default=None)
    full_parser.add_argument("--test-sizes", default=DEFAULT_TEST_SIZES)
    full_parser.add_argument("--p-fractions", default=DEFAULT_P_FRACTIONS)
    full_parser.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    full_parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    full_parser.add_argument("--forest-trees", type=int, default=50)
    full_parser.set_defaults(func=full_eval)

    ablation_parser = subparsers.add_parser("ablation_eval", help="Run the KASurv-RSF component ablation study with shared splits.")
    ablation_parser.add_argument("--datasets", default="ADNI,METABRIC,NKI70")
    ablation_parser.add_argument("--provider", required=True, choices=["openai", "anthropic"])
    ablation_parser.add_argument("--model", required=True)
    ablation_parser.add_argument("--neo4j-password", required=True)
    ablation_parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    ablation_parser.add_argument("--neo4j-username", default="neo4j")
    ablation_parser.add_argument("--neo4j-database", default="neo4j")
    ablation_parser.add_argument("--run-root", default=None)
    ablation_parser.add_argument("--keep-existing-dataset", action="store_true")
    ablation_parser.add_argument("--force-stage1", action="store_true")
    ablation_parser.add_argument("--force-stage2", action="store_true")
    ablation_parser.add_argument("--force-replications", action="store_true")
    ablation_parser.add_argument("--test-sizes", default=DEFAULT_TEST_SIZES)
    ablation_parser.add_argument("--p-fractions", default=DEFAULT_P_FRACTIONS)
    ablation_parser.add_argument("--n-reps", type=int, default=DEFAULT_N_REPS)
    ablation_parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    ablation_parser.add_argument("--forest-trees", type=int, default=50)
    ablation_parser.set_defaults(func=ablation_eval)

    plot_parser = subparsers.add_parser("plot_results", help="Build results/examples/summary.json from existing eval/benchmark folders and plot it.")
    plot_parser.add_argument("--results-root", default=str(RESULTS_ROOT))
    plot_parser.add_argument("--summary", default=str(DEFAULT_SUMMARY_PATH))
    plot_parser.add_argument("--output-dir", default=None)
    plot_parser.set_defaults(func=plot_results)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
