"""Stage 2: validate and canonicalize Stage 1 evidence with an LLM.

This stage consumes the Stage 1 JSON, then:
1. validates whether a PubTator3 feature/outcome/entity mapping matches the
   intended dataset variable definition;
2. if Stage 1 used PubMed fallback, canonicalizes article evidence into a
   controlled relation schema; and
3. writes per-paper records and aggregated edge statistics that Stage 3 can use
   deterministically to compute edge weights.

Examples:
    python src/stage2.py --provider openai --model gpt-5.4
    python src/stage2.py --provider anthropic --model claude-sonnet-4-5
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from kasurv.adni_subset import get_adni_stage2_definitions

STAGE1_DEFAULT = Path("results/stage1/adni_stage1.json")
OUTDIR = Path("results/stage2")
TEMPERATURE = 0.0
MAX_TOKENS = 4000

DATASET_DEFINITIONS = {"ADNI": get_adni_stage2_definitions()}


RELATION_TYPES = [
    "risk_factor_for",
    "protective_factor_for",
    "associated_with",
    "not_associated_with",
    "biomarker_of",
    "measure_of",
    "involved_in",
    "part_of",
    "affects",
    "expressed_in",
    "located_in",
]
POLARITIES = ["support", "contradict", "unclear"]
VALIDATION_DECISIONS = ["accept", "reject"]


class LLMClient:
    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model
        if provider == "openai":
            from openai import OpenAI

            api_key = os.environ.get("OPENAI_API_KEY") or getpass.getpass("OPENAI_API_KEY: ")
            self.client = OpenAI(api_key=api_key)
        elif provider == "anthropic":
            import anthropic

            api_key = os.environ.get("ANTHROPIC_API_KEY") or getpass.getpass("ANTHROPIC_API_KEY: ")
            self.client = anthropic.Anthropic(api_key=api_key)
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def json_response(self, prompt: str) -> dict[str, Any]:
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=TEMPERATURE,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
            )
            text = response.choices[0].message.content or "{}"
        else:
            response = self.client.messages.create(
                model=self.model,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                system="Return only valid JSON.",
                messages=[{"role": "user", "content": prompt}],
            )
            text_parts = []
            for block in response.content:
                if getattr(block, "type", None) == "text":
                    text_parts.append(block.text)
            text = "\n".join(text_parts) or "{}"
        return parse_json_object(text)


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No JSON object found in LLM response: {text[:400]}")
    return json.loads(match.group(0))


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def feature_node_id(dataset: str, feature_key: str) -> str:
    return f"dataset:{dataset}:feature:{slugify(feature_key)}"


def concept_node_id(dataset: str, concept_name: str, concept_type: str) -> str:
    return f"dataset:{dataset}:concept:{slugify(concept_type)}:{slugify(concept_name)}"


def outcome_node_id(dataset: str, outcome_name: str) -> str:
    return f"dataset:{dataset}:outcome:{slugify(outcome_name)}"


def paper_node_id(pmid: str) -> str:
    return f"paper:{slugify(pmid) if pmid else 'unknown'}"


def claim_node_id(dataset: str, feature_key: str, record: dict[str, Any], index: int) -> str:
    basis = json.dumps(
        {
            "dataset": dataset,
            "feature_key": feature_key,
            "pmid": record.get("pmid"),
            "title": record.get("title"),
            "relation_type": record.get("relation_type"),
            "polarity": record.get("polarity"),
            "bridge_concepts": record.get("bridge_concepts", []),
            "index": index,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]
    return f"dataset:{dataset}:claim:{digest}"


def normalize_concept(
    dataset: str,
    concept: dict[str, Any] | None,
    *,
    fallback_name: str,
    fallback_type: str,
    source: str,
) -> dict[str, Any]:
    raw = concept or {}
    name = str(raw.get("name") or fallback_name).strip()
    concept_type = str(raw.get("type") or fallback_type).strip()
    return {
        "id": str(raw.get("id") or concept_node_id(dataset, name, concept_type)),
        "name": name,
        "type": concept_type,
        "source": str(raw.get("source") or source),
    }


def normalize_bridge_concepts(dataset: str, values: Any) -> list[dict[str, Any]]:
    bridges: list[dict[str, Any]] = []
    if not isinstance(values, list):
        return bridges
    for raw in values:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name", "")).strip()
        concept_type = str(raw.get("type", "biomedical_concept")).strip()
        if not name:
            continue
        feature_to_bridge = str(raw.get("feature_to_bridge_relation", "associated_with"))
        bridge_to_outcome = str(raw.get("bridge_to_outcome_relation", "associated_with"))
        bridges.append(
            {
                "id": str(raw.get("id") or concept_node_id(dataset, name, concept_type)),
                "name": name,
                "type": concept_type,
                "feature_to_bridge_relation": validate_choice(feature_to_bridge, RELATION_TYPES, "feature_to_bridge_relation"),
                "bridge_to_outcome_relation": validate_choice(bridge_to_outcome, RELATION_TYPES, "bridge_to_outcome_relation"),
            }
        )
    return bridges


def load_stage1(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def top_pubtator_papers(feature_record: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    results = feature_record["pubtator3"].get("relation_search_results", {})
    if isinstance(results, dict):
        items = results.get("results", [])
        if isinstance(items, list):
            return items[:limit]
    return []


def top_pubmed_articles(feature_record: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    articles = feature_record["pubmed_fallback"].get("articles", [])
    if isinstance(articles, list):
        return articles[:limit]
    return []


def build_pubtator_validation_prompt(dataset: str, outcome: dict[str, Any], feature_key: str, feature_meta: dict[str, Any], feature_record: dict[str, Any]) -> str:
    papers = top_pubtator_papers(feature_record)
    paper_lines = []
    for paper in papers:
        paper_lines.append(
            json.dumps(
                {
                    "pmid": paper.get("pmid"),
                    "title": paper.get("title"),
                    "snippet": paper.get("text_hl"),
                },
                ensure_ascii=False,
            )
        )

    return f"""
You are validating whether a PubTator3 entity mapping and relation evidence match the intended biomedical meaning of a dataset variable.

Dataset: {dataset}
Outcome name: {outcome['name']}
Outcome definition: {outcome['definition']}
Feature key: {feature_key}
Feature name: {feature_meta['name']}
Feature definition: {feature_meta['definition']}
Expected feature concept type: {feature_meta['concept_type']}
Expected feature-to-concept relation: {feature_meta['feature_to_concept_relation']}

Selected PubTator3 feature entity:
{json.dumps(feature_record['feature'].get('selected'), ensure_ascii=False, indent=2)}

Selected PubTator3 outcome entity:
{json.dumps(outcome.get('selected'), ensure_ascii=False, indent=2)}

Top PubTator3 relation search papers:
{chr(10).join(paper_lines)}

Return one JSON object with exactly these keys:
{{
  "feature_match_decision": "accept" or "reject",
  "feature_match_reason": "short reason",
  "canonical_feature_concept": {{"name": "...", "type": "..."}},
  "canonical_outcome_concept": {{"name": "...", "type": "..."}},
  "paper_records": [
    {{
      "pmid": "...",
      "title": "...",
      "relation_type": one of {RELATION_TYPES},
      "polarity": one of {POLARITIES},
      "keep": true or false,
      "reason": "short reason",
      "bridge_concepts": [
        {{
          "name": "...",
          "type": "...",
          "feature_to_bridge_relation": one of {RELATION_TYPES},
          "bridge_to_outcome_relation": one of {RELATION_TYPES}
        }}
      ]
    }}
  ]
}}

Rules:
- Reject the feature mapping if the PubTator3 entity clearly refers to the wrong concept for the dataset variable.
- For APOE4, generic APOE is acceptable only if the paper clearly discusses APOE4, epsilon-4, carrier status, or APOE genotype in the snippet or title.
- relation_type must be chosen from the allowed list only.
- polarity means whether the paper supports relevance, contradicts relevance, or is unclear.
- keep should be true only when the paper is relevant to the intended feature and outcome meanings.
- bridge_concepts should contain at most 2 intermediate canonical concepts that connect the feature concept to the outcome concept.
- If no intermediate concept is clearly justified, return an empty list for bridge_concepts.
""".strip()


FALLBACK_FEWSHOT = """
Example 1:
Input feature definition: participant biological sex, not sexual disease or sexual behavior
Input article title: Mechanisms of sex differences in Alzheimer's disease.
Output JSON:
{
  "canonical_feature_concept": {"name": "biological sex", "type": "clinical_covariate"},
  "canonical_outcome_concept": {"name": "Alzheimer Disease", "type": "disease"},
  "paper_records": [
    {
      "pmid": "EXAMPLE1",
      "title": "Mechanisms of sex differences in Alzheimer's disease.",
      "feature_to_concept_relation": "demographic_attribute",
      "relation_type": "associated_with",
      "polarity": "support",
      "keep": true,
      "reason": "Article discusses sex differences in Alzheimer's disease.",
      "bridge_concepts": []
    }
  ]
}

Example 2:
Input feature definition: FDG-PET cerebral glucose metabolism imaging biomarker, not a gene named fdg
Input article title: Cerebral glucose metabolism in Alzheimer's disease.
Output JSON:
{
  "canonical_feature_concept": {"name": "FDG-PET cerebral glucose metabolism", "type": "imaging_biomarker"},
  "canonical_outcome_concept": {"name": "Alzheimer Disease", "type": "disease"},
  "paper_records": [
    {
      "pmid": "EXAMPLE2",
      "title": "Cerebral glucose metabolism in Alzheimer's disease.",
      "feature_to_concept_relation": "measures",
      "relation_type": "biomarker_of",
      "polarity": "support",
      "keep": true,
      "reason": "Article uses FDG-PET as an Alzheimer's disease biomarker.",
      "bridge_concepts": [
        {
          "name": "cerebral glucose hypometabolism",
          "type": "pathophysiology",
          "feature_to_bridge_relation": "measure_of",
          "bridge_to_outcome_relation": "associated_with"
        }
      ]
    }
  ]
}
""".strip()


def build_pubmed_canonicalization_prompt(dataset: str, outcome: dict[str, Any], feature_key: str, feature_meta: dict[str, Any], feature_record: dict[str, Any]) -> str:
    papers = top_pubmed_articles(feature_record)
    paper_lines = []
    for paper in papers:
        paper_lines.append(
            json.dumps(
                {
                    "pmid": paper.get("pmid"),
                    "title": paper.get("title"),
                    "abstract": paper.get("abstract"),
                },
                ensure_ascii=False,
            )
        )

    return f"""
You are canonicalizing fallback PubMed evidence into a fixed biomedical relation schema.

{FALLBACK_FEWSHOT}

Dataset: {dataset}
Outcome name: {outcome['name']}
Outcome definition: {outcome['definition']}
Feature key: {feature_key}
Feature name: {feature_meta['name']}
Feature definition: {feature_meta['definition']}
Expected feature concept type: {feature_meta['concept_type']}
Expected feature-to-concept relation: {feature_meta['feature_to_concept_relation']}

PubMed articles:
{chr(10).join(paper_lines)}

Return one JSON object with exactly these keys:
{{
  "canonical_feature_concept": {{"name": "...", "type": "..."}},
  "canonical_outcome_concept": {{"name": "...", "type": "..."}},
  "paper_records": [
    {{
      "pmid": "...",
      "title": "...",
      "feature_to_concept_relation": "...",
      "relation_type": one of {RELATION_TYPES},
      "polarity": one of {POLARITIES},
      "keep": true or false,
      "reason": "short reason",
      "bridge_concepts": [
        {{
          "name": "...",
          "type": "...",
          "feature_to_bridge_relation": one of {RELATION_TYPES},
          "bridge_to_outcome_relation": one of {RELATION_TYPES}
        }}
      ]
    }}
  ]
}}

Rules:
- Canonicalize the feature to the intended dataset meaning, not to unrelated entity matches.
- feature_to_concept_relation should usually be one of: measures, demographic_attribute, is_variant_of.
- relation_type must be chosen from the allowed list only.
- polarity means whether the paper supports relevance, contradicts relevance, or is unclear.
- keep should be true only if the article is about the intended feature meaning and the intended outcome.
- bridge_concepts should contain at most 2 intermediate canonical concepts that connect the feature concept to the outcome concept.
- If no intermediate concept is clearly justified, return an empty list for bridge_concepts.
""".strip()


def validate_choice(value: str, allowed: list[str], field: str) -> str:
    if value not in allowed:
        raise ValueError(f"Invalid {field}: {value}")
    return value


def normalize_paper_record(dataset: str, record: dict[str, Any], source: str, default_feature_to_concept: str | None = None) -> dict[str, Any]:
    normalized = {
        "pmid": str(record.get("pmid", "")),
        "title": str(record.get("title", "")),
        "source": source,
        "feature_to_concept_relation": str(record.get("feature_to_concept_relation") or default_feature_to_concept or ""),
        "relation_type": validate_choice(str(record.get("relation_type", "associated_with")), RELATION_TYPES, "relation_type"),
        "polarity": validate_choice(str(record.get("polarity", "unclear")), POLARITIES, "polarity"),
        "keep": bool(record.get("keep", False)),
        "reason": str(record.get("reason", "")),
        "bridge_concepts": [],
    }
    normalized["bridge_concepts"] = normalize_bridge_concepts(dataset, record.get("bridge_concepts", []))
    return normalized


def aggregate_feature(
    dataset: str,
    feature_key: str,
    feature_meta: dict[str, Any],
    canonical_feature: dict[str, Any],
    canonical_outcome: dict[str, Any],
    outcome_name: str,
    paper_records: list[dict[str, Any]],
    feature_match_decision: str,
) -> dict[str, Any]:
    kept = [r for r in paper_records if r["keep"]]
    support = sum(r["polarity"] == "support" for r in kept)
    contradict = sum(r["polarity"] == "contradict" for r in kept)
    unclear = sum(r["polarity"] == "unclear" for r in kept)
    feature_included = feature_match_decision == "accept" and not (support > 0 and contradict > 0)
    exclusion_reason = None
    if feature_match_decision != "accept":
        exclusion_reason = "feature_entity_rejected"
    elif support > 0 and contradict > 0:
        exclusion_reason = "direct_support_and_contradiction_conflict"

    edge_stats: dict[tuple[str, str, str], dict[str, Any]] = {}
    concept_index: dict[str, dict[str, Any]] = {
        canonical_feature["id"]: canonical_feature,
        canonical_outcome["id"]: canonical_outcome,
    }
    claims: list[dict[str, Any]] = []

    for idx, record in enumerate(kept):
        for bridge in record.get("bridge_concepts", []):
            concept_index[bridge["id"]] = {
                "id": bridge["id"],
                "name": bridge["name"],
                "type": bridge["type"],
                "source": "stage2_bridge_concept",
            }

        edge_defs = [
            (
                feature_node_id(dataset, feature_key),
                canonical_feature["id"],
                record["feature_to_concept_relation"] or feature_meta["feature_to_concept_relation"],
            )
        ]
        bridge_concepts = record.get("bridge_concepts", [])
        if bridge_concepts:
            for bridge in bridge_concepts:
                edge_defs.append(
                    (
                        canonical_feature["id"],
                        bridge["id"],
                        bridge["feature_to_bridge_relation"],
                    )
                )
                edge_defs.append(
                    (
                        bridge["id"],
                        canonical_outcome["id"],
                        bridge["bridge_to_outcome_relation"],
                    )
                )
        else:
            edge_defs.append(
                (
                    canonical_feature["id"],
                    canonical_outcome["id"],
                    record["relation_type"],
                )
            )

        for edge in edge_defs:
            if edge not in edge_stats:
                edge_stats[edge] = {
                    "source": edge[0],
                    "target": edge[1],
                    "relation_type": edge[2],
                    "support_pmids": [],
                    "contradict_pmids": [],
                    "unclear_pmids": [],
                }
            bucket = f"{record['polarity']}_pmids"
            edge_stats[edge][bucket].append(record["pmid"])

        claims.append(
            {
                "id": claim_node_id(dataset, feature_key, record, idx),
                "dataset": dataset,
                "feature_key": feature_key,
                "feature_id": feature_node_id(dataset, feature_key),
                "feature_concept_id": canonical_feature["id"],
                "outcome_concept_id": canonical_outcome["id"],
                "outcome_id": outcome_node_id(dataset, outcome_name),
                "paper_id": paper_node_id(record["pmid"]),
                "pmid": record["pmid"],
                "title": record["title"],
                "relation_type": record["relation_type"],
                "polarity": record["polarity"],
                "source": record["source"],
                "reason": record["reason"],
                "feature_to_concept_relation": record["feature_to_concept_relation"] or feature_meta["feature_to_concept_relation"],
                "bridge_concepts": record.get("bridge_concepts", []),
            }
        )

    for stats in edge_stats.values():
        stats["n_supporting_papers"] = len(stats["support_pmids"])
        stats["n_contradicting_papers"] = len(stats["contradict_pmids"])
        stats["n_unclear_papers"] = len(stats["unclear_pmids"])

    return {
        "canonical_feature_concept": canonical_feature,
        "canonical_outcome_concept": canonical_outcome,
        "n_supporting_papers": support,
        "n_contradicting_papers": contradict,
        "n_unclear_papers": unclear,
        "n_kept_papers": len(kept),
        "feature_included": feature_included,
        "exclusion_reason": exclusion_reason,
        "concepts": sorted(concept_index.values(), key=lambda item: item["id"]),
        "claims": claims,
        "edge_statistics": list(edge_stats.values()),
    }


def process_feature(llm: LLMClient, dataset: str, outcome: dict[str, Any], feature_key: str, feature_meta: dict[str, Any], feature_record: dict[str, Any]) -> dict[str, Any]:
    if feature_record["pubmed_fallback"].get("used", False):
        route = "pubmed_fallback"
        prompt = build_pubmed_canonicalization_prompt(dataset, outcome, feature_key, feature_meta, feature_record)
        response = llm.json_response(prompt)
        feature_match_decision = "accept"
        feature_match_reason = "fallback canonicalization used"
        default_feature_to_concept = feature_meta["feature_to_concept_relation"]
    else:
        route = "pubtator3_validation"
        prompt = build_pubtator_validation_prompt(dataset, outcome, feature_key, feature_meta, feature_record)
        response = llm.json_response(prompt)
        feature_match_decision = validate_choice(response.get("feature_match_decision", "reject"), VALIDATION_DECISIONS, "feature_match_decision")
        feature_match_reason = str(response.get("feature_match_reason", ""))
        default_feature_to_concept = feature_meta["feature_to_concept_relation"]

    canonical_feature = normalize_concept(
        dataset,
        response.get("canonical_feature_concept"),
        fallback_name=feature_meta["name"],
        fallback_type=feature_meta["concept_type"],
        source=route,
    )
    canonical_outcome = normalize_concept(
        dataset,
        response.get("canonical_outcome_concept"),
        fallback_name=outcome["name"],
        fallback_type=outcome["concept_type"],
        source=route,
    )
    raw_records = response.get("paper_records", [])
    paper_records = [
        normalize_paper_record(dataset, record, route, default_feature_to_concept)
        for record in raw_records
        if isinstance(record, dict)
    ]
    aggregate = aggregate_feature(
        dataset,
        feature_key,
        feature_meta,
        canonical_feature,
        canonical_outcome,
        outcome["name"],
        paper_records,
        feature_match_decision,
    )

    return {
        "route": route,
        "feature_match_decision": feature_match_decision,
        "feature_match_reason": feature_match_reason,
        "llm_response": response,
        "paper_records": paper_records,
        "aggregate": aggregate,
    }


def build_stage2_bundle(stage1: dict[str, Any], provider: str, model: str, stage1_source: Path) -> dict[str, Any]:
    dataset = stage1["dataset"]
    dataset_defs = DATASET_DEFINITIONS[dataset]
    llm = LLMClient(provider=provider, model=model)

    outcome = {
        "name": dataset_defs["outcome"]["name"],
        "definition": dataset_defs["outcome"]["definition"],
        "concept_type": dataset_defs["outcome"]["concept_type"],
        "selected": stage1["outcome"].get("selected"),
    }

    features = {}
    feature_items = list(stage1["features"].items())
    for feature_key, feature_record in tqdm(feature_items, desc=f"Stage 2 [{dataset}]", unit="feature"):
        feature_meta = dataset_defs["features"][feature_key]
        features[feature_key] = process_feature(llm, dataset, outcome, feature_key, feature_meta, feature_record)

    return {
        "dataset": dataset,
        "provider": provider,
        "model": model,
        "schema_version": "stage2_claim_graph_v1",
        "stage1_source": str(stage1_source),
        "outcome": outcome,
        "features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 validation/canonicalization on Stage 1 output.")
    parser.add_argument("--stage1", default=str(STAGE1_DEFAULT))
    parser.add_argument("--provider", required=True, choices=["openai", "anthropic"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    stage1 = load_stage1(Path(args.stage1))
    stage1_path = Path(args.stage1)
    payload = build_stage2_bundle(stage1, args.provider, args.model, stage1_path)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    outpath = Path(args.out) if args.out else OUTDIR / f"{stage1['dataset'].lower()}_stage2_{args.provider}.json"
    outpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(outpath)


if __name__ == "__main__":
    main()
