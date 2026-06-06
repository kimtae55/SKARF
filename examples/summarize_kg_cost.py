from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def read_summary(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def usage_total_tokens(*usage_payloads: dict) -> int:
    total = 0
    for usage in usage_payloads:
        if not usage:
            continue
        try:
            total += int(usage.get("total_tokens", 0) or 0)
        except (TypeError, ValueError):
            continue
    return total


def row_from_summary(summary: dict) -> dict[str, object]:
    workload = dict(summary.get("workload", {}) or {})
    runtime = dict(summary.get("runtime_seconds", {}) or {})
    stage2_usage = dict(summary.get("stage2_llm_usage", {}) or {})
    annotation_usage = dict(workload.get("tcga_annotation_llm_usage", {}) or {})
    features = int(workload.get("features", 0) or 0)
    covered = int(workload.get("pubmed_covered_features", 0) or 0)
    coverage = (covered / features) if features else 0.0
    total_tokens = usage_total_tokens(stage2_usage, annotation_usage)
    return {
        "dataset": summary.get("dataset", ""),
        "features": features,
        "pubmed_covered": covered,
        "pubmed_coverage_pct": 100.0 * coverage,
        "retrieved_abstracts": int(workload.get("retrieved_abstracts", 0) or 0),
        "llm_verified_records": int(workload.get("llm_verified_records", 0) or 0),
        "retained_claims": int(workload.get("retained_claims", 0) or 0),
        "support_claims": int(workload.get("support_claims", 0) or 0),
        "contradiction_claims": int(workload.get("contradiction_claims", 0) or 0),
        "runtime_minutes": float(runtime.get("total", 0.0) or 0.0) / 60.0,
        "stage2_api_calls": int(stage2_usage.get("api_calls", 0) or 0),
        "total_tokens": total_tokens,
    }


def print_csv(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "dataset",
        "features",
        "pubmed_covered",
        "pubmed_coverage_pct",
        "retrieved_abstracts",
        "llm_verified_records",
        "retained_claims",
        "support_claims",
        "contradiction_claims",
        "runtime_minutes",
        "stage2_api_calls",
        "total_tokens",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)


def print_latex(rows: list[dict[str, object]]) -> None:
    print(r"\begin{tabular}{lrrrrrrr}")
    print(r"\toprule")
    print(r"Dataset & Features & Covered & Abstracts & Verified & Claims & Runtime (min) & Tokens \\")
    print(r"\midrule")
    for row in rows:
        print(
            f"{row['dataset']} & "
            f"{row['features']} & "
            f"{row['pubmed_covered']} ({row['pubmed_coverage_pct']:.1f}\\%) & "
            f"{row['retrieved_abstracts']} & "
            f"{row['llm_verified_records']} & "
            f"{row['retained_claims']} & "
            f"{row['runtime_minutes']:.1f} & "
            f"{row['total_tokens']:,} \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize isolated KG construction runtime/token artifacts.")
    parser.add_argument("--run-root", default="results/examples/kg_cost_table")
    parser.add_argument("--datasets", default="ADNI,METABRIC,TCGA")
    parser.add_argument("--format", choices=["csv", "latex"], default="csv")
    args = parser.parse_args()

    run_root = Path(args.run_root)
    rows = []
    for dataset in [item.strip().upper() for item in args.datasets.split(",") if item.strip()]:
        summary_path = run_root / dataset.lower() / "kg_cost_summary.json"
        rows.append(row_from_summary(read_summary(summary_path)))

    if args.format == "latex":
        print_latex(rows)
    else:
        print_csv(rows)


if __name__ == "__main__":
    main()
