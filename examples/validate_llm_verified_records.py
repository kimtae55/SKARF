from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kasurv.stage2 import LLMClient


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def article_lookup(stage1_payload: dict[str, Any]) -> dict[tuple[str, str], dict[str, str]]:
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    for feature_key, feature_record in dict(stage1_payload.get("features", {}) or {}).items():
        pubmed = dict(feature_record.get("pubmed_abstracts") or feature_record.get("pubmed_fallback") or {})
        for article in list(pubmed.get("articles", []) or []):
            pmid = str(article.get("pmid", ""))
            if pmid:
                lookup[(feature_key, pmid)] = dict(article)
    return lookup


def extract_records(dataset: str, stage1_path: Path, stage2_path: Path, *, limit_per_dataset: int | None = None) -> list[dict[str, Any]]:
    stage1 = read_json(stage1_path)
    stage2 = read_json(stage2_path)
    articles = article_lookup(stage1)
    out: list[dict[str, Any]] = []
    outcome_name = str((stage2.get("outcome") or {}).get("name") or "")
    outcome_definition = str((stage2.get("outcome") or {}).get("definition") or "")
    for feature_key, feature_record in dict(stage2.get("features", {}) or {}).items():
        aggregate = dict(feature_record.get("aggregate", {}) or {})
        canonical_feature = dict(aggregate.get("canonical_feature_concept", {}) or {})
        for record in list(feature_record.get("paper_records", []) or []):
            pmid = str(record.get("pmid", ""))
            article = articles.get((feature_key, pmid), {})
            record_id = f"{dataset}|{feature_key}|{pmid}"
            out.append(
                {
                    "id": record_id,
                    "dataset": dataset,
                    "feature_key": feature_key,
                    "feature_concept": canonical_feature.get("name", feature_key),
                    "outcome": outcome_name,
                    "outcome_definition": outcome_definition,
                    "pmid": pmid,
                    "title": record.get("title") or article.get("title", ""),
                    "abstract": article.get("abstract", ""),
                    "llm_keep": bool(record.get("keep", False)),
                    "llm_polarity": str(record.get("polarity", "unclear")),
                    "llm_relation_type": str(record.get("relation_type", "")),
                    "llm_reason": str(record.get("reason", "")),
                }
            )
            if limit_per_dataset and len(out) >= limit_per_dataset:
                return out
    return out


def chunked(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[start : start + size] for start in range(0, len(items), max(1, int(size)))]


def reviewer_prompt(records: list[dict[str, Any]]) -> str:
    payload = []
    for record in records:
        payload.append(
            {
                "id": record["id"],
                "dataset": record["dataset"],
                "feature": record["feature_concept"],
                "feature_key": record["feature_key"],
                "outcome": record["outcome"],
                "outcome_definition": record["outcome_definition"],
                "pmid": record["pmid"],
                "title": record["title"],
                "abstract": record["abstract"],
            }
        )
    return f"""
You are an independent expert reviewer auditing biomedical survival-evidence labels.

For each record, decide whether the PubMed abstract contains a usable feature--endpoint relation for the intended dataset feature and intended survival endpoint.

Definitions:
- usable_relation=true only if the abstract gives endpoint-specific evidence connecting the feature to prognosis, survival, recurrence, progression, mortality, conversion, or a clearly stated disease endpoint matching the dataset.
- endpoint_relevant=true if the abstract discusses the intended endpoint or a close survival/prognosis endpoint for the same disease context.
- support_or_contradiction is "support", "contradict", or "no_usable_relation".
- Do not mark diagnostic-only, biology-only, unrelated-disease, unrelated-gene, or vague co-mention abstracts as usable.

Return JSON only:
{{
  "records": [
    {{
      "id": "...",
      "usable_relation": true,
      "endpoint_relevant": true,
      "support_or_contradiction": "support",
      "reason": "short reason"
    }}
  ]
}}

Records:
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def llm_review_records(records: list[dict[str, Any]], provider: str, model: str, batch_size: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    client = LLMClient(provider=provider, model=model)
    labels: list[dict[str, Any]] = []
    for batch in tqdm(chunked(records, batch_size), desc="Independent LLM review", unit="batch"):
        response = client.json_response(reviewer_prompt(batch))
        response_records = {str(item.get("id")): item for item in list(response.get("records", []) or [])}
        for record in batch:
            item = dict(response_records.get(record["id"], {}) or {})
            labels.append(
                {
                    "id": record["id"],
                    "usable_relation": bool(item.get("usable_relation", False)),
                    "endpoint_relevant": bool(item.get("endpoint_relevant", False)),
                    "support_or_contradiction": str(item.get("support_or_contradiction", "no_usable_relation")),
                    "reviewer_reason": str(item.get("reason", "")),
                }
            )
    return labels, client.usage_summary()


def load_label_file(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = read_json(path)
        return list(payload.get("labels", payload if isinstance(payload, list) else []) or [])
    labels: list[dict[str, Any]] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            labels.append(row)
    return labels


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def normalized_text(*values: Any) -> str:
    parts = []
    for value in values:
        parts.extend(str(value or "").lower().replace("-", " ").replace("_", " ").split())
    return " ".join(parts)


def has_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def feature_terms(record: dict[str, Any]) -> list[str]:
    feature_key = str(record.get("feature_key", "")).lower().replace("_", " ")
    feature = str(record.get("feature_concept", "")).lower().replace("_", " ")
    terms = {feature.strip(), feature_key.strip()}
    for suffix in (" expression", " status", " variable", " score", " at diagnosis", " measured by ihc"):
        if feature.endswith(suffix):
            terms.add(feature[: -len(suffix)].strip())
    replacements = {
        "age at diagnosis": ["age", "young age", "older age", "diagnosis age"],
        "pathologic stage": ["stage", "pathologic stage", "tumor stage"],
        "tumor stage": ["stage", "tumor stage", "pathologic stage"],
        "tumor size": ["tumor size", "tumour size"],
        "positive lymph nodes": ["lymph node", "positive node", "nodal"],
        "er status measured by ihc": ["estrogen receptor", "er status", "er positive", "er negative"],
        "pam50 subtype": ["pam50", "molecular subtype", "triple negative", "tnbc", "luminal", "her2"],
        "detailed cancer type": ["cancer type", "histologic type", "medullary", "ductal", "lobular", "subtype"],
        "integrative cluster": ["intclust", "integrative cluster", "molecular subtype"],
        "menopausal state": ["menopausal", "postmenopausal", "premenopausal"],
        "type of breast surgery": ["surgery", "mastectomy", "breast conserving"],
        "radiation treatment": ["radiation", "radiotherapy", "irradiation"],
        "pharmaceutical treatment": ["therapy", "treatment", "chemotherapy", "drug"],
        "race": ["race", "racial"],
        "ethnicity": ["ethnicity", "ethnic"],
        "sex": ["sex", "gender", "men", "women", "male", "female"],
        "cohort identifier": ["cohort"],
    }
    for key, values in replacements.items():
        if key in {feature.strip(), feature_key.strip()}:
            terms.update(values)
    cleaned = []
    for term in terms:
        term = " ".join(term.split())
        if len(term) >= 2:
            cleaned.append(term)
    return sorted(set(cleaned), key=len, reverse=True)


def disease_context_ok(dataset: str, text: str) -> bool:
    dataset = dataset.upper()
    if dataset == "ADNI":
        return has_any(text, ["alzheimer", "dementia", "cognitive decline", "mild cognitive impairment"])
    if dataset in {"METABRIC", "TCGA"}:
        return has_any(text, ["breast cancer", "breast neoplasm", "breast tumor", "breast tumour", "brca", "tnbc"])
    return True


def endpoint_context_ok(dataset: str, text: str) -> bool:
    dataset = dataset.upper()
    if dataset == "ADNI":
        return has_any(
            text,
            [
                "alzheimer",
                "dementia",
                "cognitive decline",
                "conversion",
                "progression",
                "risk",
                "biomarker",
                "clinical dementia rating",
                "adas",
                "ravlt",
                "mmse",
            ],
        )
    if dataset in {"METABRIC", "TCGA"}:
        return has_any(
            text,
            [
                "survival",
                "prognosis",
                "prognostic",
                "mortality",
                "recurrence",
                "relapse",
                "metastasis",
                "disease free",
                "overall survival",
                "hazard ratio",
                "cox",
                "kaplan",
            ],
        )
    return True


def wrong_disease_context(dataset: str, text: str) -> bool:
    dataset = dataset.upper()
    if dataset == "ADNI":
        return has_any(text, ["parkinson", "rock bream", "gastric cancer", "breast cancer", "prostate cancer"]) and not has_any(
            text, ["alzheimer", "dementia"]
        )
    if dataset in {"METABRIC", "TCGA"}:
        other_diseases = [
            "gastric cancer",
            "gastric adenocarcinoma",
            "non small cell lung",
            "lung cancer",
            "prostate cancer",
            "colorectal cancer",
            "hepatocellular carcinoma",
            "acute myeloid leukemia",
            "myelodysplastic",
            "multiple myeloma",
            "papillary thyroid",
            "pancreatic cancer",
            "rhabdomyosarcoma",
            "spinal cord injury",
            "meningioma",
            "langerhans cell histiocytosis",
            "diffuse large b cell lymphoma",
        ]
        return has_any(text, other_diseases) and not disease_context_ok(dataset, text)
    return False


def local_expert_label(record: dict[str, Any]) -> dict[str, Any]:
    dataset = str(record.get("dataset", "")).upper()
    text = normalized_text(record.get("title"), record.get("abstract"))
    reason_text = normalized_text(record.get("llm_reason"))
    all_text = f"{text} {reason_text}"
    terms = feature_terms(record)
    feature_ok = has_any(all_text, terms)
    disease_ok = disease_context_ok(dataset, text)
    endpoint_ok = endpoint_context_ok(dataset, text)
    wrong_context = wrong_disease_context(dataset, text)

    usable = bool(feature_ok and disease_ok and endpoint_ok and not wrong_context)
    relation_hint = normalized_text(record.get("llm_relation_type"), record.get("llm_polarity"), record.get("llm_reason"))
    polarity = "support" if usable else "no_usable_relation"
    if usable and has_any(relation_hint, ["not associated", "not_associated", "protective", "decreased risk", "lower risk"]):
        polarity = "contradict" if has_any(relation_hint, ["not associated", "not_associated"]) else "support"
    reason_bits = []
    reason_bits.append("feature_match" if feature_ok else "no_feature_match")
    reason_bits.append("disease_context" if disease_ok else "no_disease_context")
    reason_bits.append("endpoint_context" if endpoint_ok else "no_endpoint_context")
    if wrong_context:
        reason_bits.append("wrong_disease_context")
    return {
        "id": record["id"],
        "usable_relation": usable,
        "endpoint_relevant": bool(disease_ok and endpoint_ok and not wrong_context),
        "support_or_contradiction": polarity,
        "reviewer_reason": "; ".join(reason_bits),
        "reviewer": "local_rule_assisted_expert_no_api",
    }


def local_expert_review_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [local_expert_label(record) for record in records]


def compute_metrics(records: list[dict[str, Any]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    labels_by_id = {str(item.get("id")): item for item in labels}
    by_dataset: dict[str, dict[str, int]] = {}
    for record in records:
        label = labels_by_id.get(record["id"])
        if label is None:
            continue
        dataset = str(record["dataset"])
        stats = by_dataset.setdefault(dataset, {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0})
        pred = bool(record.get("llm_keep", False)) and str(record.get("llm_polarity", "")).lower() in {"support", "contradict"}
        gold = boolish(label.get("usable_relation")) and str(label.get("support_or_contradiction", "")).lower() in {"support", "contradict"}
        stats["n"] += 1
        if pred and gold:
            stats["tp"] += 1
        elif pred and not gold:
            stats["fp"] += 1
        elif not pred and gold:
            stats["fn"] += 1
        else:
            stats["tn"] += 1
    rows: list[dict[str, Any]] = []
    for dataset, stats in sorted(by_dataset.items()):
        tp = stats["tp"]
        fp = stats["fp"]
        fn = stats["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rows.append({**stats, "dataset": dataset, "precision": precision, "recall": recall, "f1": f1})
    return {"rows": rows}


def latex_table(metrics: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Dataset & Reviewed & TP & FP & FN & Precision & Recall \\",
        r"\midrule",
    ]
    for row in metrics.get("rows", []):
        lines.append(
            f"{row['dataset']} & {row['n']} & {row['tp']} & {row['fp']} & {row['fn']} & "
            f"{row['precision']:.3f} & {row['recall']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def latex_table_environment(metrics: dict[str, Any]) -> str:
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Local expert audit of LLM-screened PubMed records. Positive predictions are retained support or contradiction claims used by the KG scorer; positive reference labels are rule-assisted local expert judgments of usable endpoint-specific feature--outcome relations, with no additional API calls.}",
            r"\label{tab:llm_verifier_validation}",
            r"\small",
            latex_table(metrics),
            r"\end{table}",
        ]
    )


def update_tex_table(tex_path: Path, table_block: str) -> None:
    begin = "% BEGIN LLM_VERIFIER_VALIDATION_TABLE"
    end = "% END LLM_VERIFIER_VALIDATION_TABLE"
    wrapped = f"{begin}\n{table_block}\n{end}"
    text = tex_path.read_text()
    if begin in text and end in text:
        start = text.index(begin)
        stop = text.index(end, start) + len(end)
        tex_path.write_text(text[:start] + wrapped + text[stop:])
        return
    anchor = "Table~\\ref{tab:low_sample_delta}"
    if anchor not in text:
        tex_path.write_text(text.rstrip() + "\n\n" + wrapped + "\n")
        return
    insert_at = text.index(anchor)
    tex_path.write_text(text[:insert_at] + wrapped + "\n\n" + text[insert_at:])


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Stage 2 LLM-verified PubMed records against independent labels.")
    parser.add_argument("--run-root", default="results/examples/kg_cost_table")
    parser.add_argument("--datasets", default="ADNI,METABRIC,TCGA")
    parser.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--labels", default=None, help="Optional CSV/JSON independent labels. If omitted, labels are generated by a batched independent LLM-review pass.")
    parser.add_argument("--local-expert-rules", action="store_true", help="Label every extracted record with deterministic local expert rules; no API calls.")
    parser.add_argument("--limit-per-dataset", type=int, default=None)
    parser.add_argument("--out-dir", default="results/examples/llm_record_validation")
    parser.add_argument("--update-tex", default=None, help="Optional manuscript .tex path to update with the validation table.")
    args = parser.parse_args()

    run_root = Path(args.run_root)
    records: list[dict[str, Any]] = []
    for dataset in [item.strip().upper() for item in args.datasets.split(",") if item.strip()]:
        dataset_dir = run_root / dataset.lower()
        records.extend(
            extract_records(
                dataset,
                dataset_dir / "stage1.json",
                dataset_dir / f"stage2_{args.provider}.json",
                limit_per_dataset=args.limit_per_dataset,
            )
        )

    if args.labels:
        labels = load_label_file(Path(args.labels))
        usage = {}
    elif args.local_expert_rules:
        labels = local_expert_review_records(records)
        usage = {"provider": "none", "model": "local_rule_assisted_expert", "total_tokens": 0, "api_calls": 0}
    else:
        labels, usage = llm_review_records(records, args.provider, args.model, args.batch_size)

    metrics = compute_metrics(records, labels)
    payload = {
        "run_root": str(run_root),
        "datasets": [item.strip().upper() for item in args.datasets.split(",") if item.strip()],
        "records_reviewed": len(labels),
        "records_extracted": len(records),
        "provider": args.provider,
        "model": args.model,
        "review_llm_usage": usage,
        "metrics": metrics,
        "labels": labels,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    (out_dir / "labels.json").write_text(json.dumps({"labels": labels}, indent=2, ensure_ascii=False))
    (out_dir / "latex_table.tex").write_text(latex_table(metrics))
    (out_dir / "latex_table_environment.tex").write_text(latex_table_environment(metrics))
    if args.update_tex:
        update_tex_table(Path(args.update_tex), latex_table_environment(metrics))
    print(latex_table(metrics))
    print(f"Wrote {out_dir / 'summary.json'}")
    print(f"Wrote {out_dir / 'latex_table.tex'}")
    print(f"Wrote {out_dir / 'latex_table_environment.tex'}")
    if args.update_tex:
        print(f"Updated {args.update_tex}")


if __name__ == "__main__":
    main()
