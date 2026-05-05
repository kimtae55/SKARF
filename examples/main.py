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

from kasurv import KnowledgeGraph, build
from kasurv.adni_subset import get_adni_model_feature_columns
from kasurv.stage4 import (
    fit_knowledge_adaptive_group_lasso_cox,
    fit_knowledge_adaptive_lasso_cox,
    fit_knowledge_group_random_survival_forest,
    fit_knowledge_random_survival_forest,
)


TIME_COL = "duration"
EVENT_COL = "event"
DEFAULT_MODELS = [
    "ka_adaptive_lasso_cox",
    "ka_adaptive_group_lasso_cox",
    "ka_random_survival_forest",
    "ka_group_random_survival_forest",
]
RESULTS_ROOT = Path("results/examples")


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
        raise ImportError("scikit-survival is required for the example. Install it with: pip install scikit-survival") from exc
    return float(concordance_index_censored(event.astype(bool), time.astype(float), risk.astype(float))[0])


def summarize_scores(title: str, values: dict[str, float]) -> None:
    print(f"\n{title}")
    for key, value in sorted(values.items()):
        print(f"  {key}: {value:.4f}")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_models(value: str | None) -> list[str]:
    if not value:
        return list(DEFAULT_MODELS)
    items = [item.strip() for item in value.split(",") if item.strip()]
    invalid = sorted(set(items) - set(DEFAULT_MODELS))
    if invalid:
        raise ValueError(f"Unknown model names: {', '.join(invalid)}")
    return items


def default_run_dir(tag: str) -> Path:
    return RESULTS_ROOT / f"adni_{tag}_{timestamp()}"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text())


def build_kg(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir) if args.run_dir else default_run_dir("build")
    run_dir.mkdir(parents=True, exist_ok=True)
    stage1_out = run_dir / "stage1.json"
    stage2_out = run_dir / f"stage2_{args.provider}.json"
    manifest_path = run_dir / "kg_manifest.json"

    kg = build(
        dataset="ADNI",
        provider=args.provider,
        model=args.model,
        stage1_out=stage1_out,
        stage2_out=stage2_out,
        neo4j_uri=args.neo4j_uri,
        neo4j_username=args.neo4j_username,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
        replace_dataset=not args.keep_existing_dataset,
    )
    graph_dir = run_dir / "graph"
    graph_artifacts = kg.write_visualization_bundle(graph_dir)
    kg.close()

    manifest = {
        "dataset": "ADNI",
        "provider": args.provider,
        "model": args.model,
        "created_at": datetime.now().isoformat(),
        "adni_path": str(Path(args.adni_path).resolve()),
        "run_dir": str(run_dir.resolve()),
        "stage1_path": str(stage1_out.resolve()),
        "stage2_path": str(stage2_out.resolve()),
        "graph_artifacts": graph_artifacts,
        "neo4j": {
            "uri": args.neo4j_uri,
            "username": args.neo4j_username,
            "database": args.neo4j_database,
        },
        "feature_columns": get_adni_model_feature_columns(args.adni_path),
    }
    write_json(manifest_path, manifest)
    print(f"KG built and saved to Neo4j. Manifest: {manifest_path}")
    print(f"Stage 1 JSON: {stage1_out}")
    print(f"Stage 2 JSON: {stage2_out}")
    print(f"Graph JSON: {graph_artifacts['json']}")
    print(f"Graph GraphML: {graph_artifacts['graphml']}")


def run_models(args: argparse.Namespace) -> None:
    manifest = load_manifest(Path(args.manifest))
    run_dir = Path(manifest["run_dir"])
    stage2_path = Path(manifest["stage2_path"])
    adni_path = Path(args.adni_path or manifest["adni_path"])
    neo4j_cfg = manifest["neo4j"]

    kg = KnowledgeGraph.from_stage2_file(
        stage2_path,
        uri=args.neo4j_uri or neo4j_cfg["uri"],
        username=args.neo4j_username or neo4j_cfg["username"],
        password=args.neo4j_password,
        database=args.neo4j_database or neo4j_cfg["database"],
    )

    cox_w, rsf_w = kg.score(group=False)
    cox_wg, rsf_wg = kg.score(group=True)
    score_info = kg.last_score_info or {}
    group_assignments = score_info.get("group_assignments", {})

    summarize_scores("Feature-level KA Cox weights", cox_w)
    summarize_scores("Feature-level KA RSF scores", rsf_w)
    summarize_scores("Group-level KA Cox weights", cox_wg)
    summarize_scores("Group-level KA RSF scores", rsf_wg)
    if group_assignments:
        print("\nGroup assignments")
        for feature_name, group_name in sorted(group_assignments.items()):
            print(f"  {feature_name}: {group_name}")

    x, time, event, feature_names = load_adni_data(adni_path)
    x_train, x_test, time_train, time_test, event_train, event_test = train_test_split(
        x,
        time,
        event,
        test_size=float(args.test_size),
        random_state=int(args.seed),
        stratify=event.astype(int),
    )

    selected_models = parse_models(args.models)
    results: dict[str, float] = {}

    if "ka_adaptive_lasso_cox" in selected_models:
        model = fit_knowledge_adaptive_lasso_cox(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_weights=cox_w,
            lam=args.cox_lam,
        )
        results["ka_adaptive_lasso_cox"] = cindex(event_test, time_test, model.predict_risk(x_test))

    if "ka_adaptive_group_lasso_cox" in selected_models:
        model = fit_knowledge_adaptive_group_lasso_cox(
            x_train,
            time_train,
            event_train,
            feature_names,
            group_assignments=group_assignments or {name: name for name in feature_names},
            group_weights=cox_wg,
            lam=args.cox_lam,
        )
        results["ka_adaptive_group_lasso_cox"] = cindex(event_test, time_test, model.predict_risk(x_test))

    if "ka_random_survival_forest" in selected_models:
        model = fit_knowledge_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_scores=rsf_w,
            n_estimators=args.forest_trees,
            random_state=args.seed,
        )
        results["ka_random_survival_forest"] = cindex(event_test, time_test, model.predict_risk(x_test))

    if "ka_group_random_survival_forest" in selected_models:
        model = fit_knowledge_group_random_survival_forest(
            x_train,
            time_train,
            event_train,
            feature_names,
            feature_scores=rsf_w,
            group_assignments=group_assignments or {name: name for name in feature_names},
            group_scores=rsf_wg,
            n_estimators=args.forest_trees,
            random_state=args.seed,
        )
        results["ka_group_random_survival_forest"] = cindex(event_test, time_test, model.predict_risk(x_test))

    print("\nTest-set C-index")
    for name, value in results.items():
        print(f"  {name}: {value:.4f}")

    score_path = run_dir / "score_info.json"
    model_path = run_dir / "model_results.json"
    write_json(score_path, score_info)
    write_json(model_path, {
        "dataset": "ADNI",
        "adni_path": str(adni_path.resolve()),
        "models": selected_models,
        "seed": int(args.seed),
        "test_size": float(args.test_size),
        "cox_lam": float(args.cox_lam),
        "forest_trees": int(args.forest_trees),
        "results": results,
    })
    print(f"Saved score metadata: {score_path}")
    print(f"Saved model results: {model_path}")
    kg.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end ADNI example for KASurv.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    build_parser = subparsers.add_parser("build_kg", help="Run Stage 1-3 and save a KG manifest.")
    build_parser.add_argument("--provider", required=True, choices=["openai", "anthropic"])
    build_parser.add_argument("--model", required=True)
    build_parser.add_argument("--adni-path", default="data/ADNI/adni_baseline_imputed.csv")
    build_parser.add_argument("--neo4j-password", required=True)
    build_parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    build_parser.add_argument("--neo4j-username", default="neo4j")
    build_parser.add_argument("--neo4j-database", default="neo4j")
    build_parser.add_argument("--run-dir", default=None)
    build_parser.add_argument("--keep-existing-dataset", action="store_true")
    build_parser.set_defaults(func=build_kg)

    run_parser = subparsers.add_parser("run_models", help="Load a saved KG manifest and fit survival models.")
    run_parser.add_argument("--manifest", required=True)
    run_parser.add_argument("--neo4j-password", required=True)
    run_parser.add_argument("--neo4j-uri", default=None)
    run_parser.add_argument("--neo4j-username", default=None)
    run_parser.add_argument("--neo4j-database", default=None)
    run_parser.add_argument("--adni-path", default=None)
    run_parser.add_argument("--models", default=None)
    run_parser.add_argument("--test-size", type=float, default=0.25)
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--cox-lam", type=float, default=0.1)
    run_parser.add_argument("--forest-trees", type=int, default=50)
    run_parser.set_defaults(func=run_models)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
