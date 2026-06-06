"""Stage 2: validate and canonicalize Stage 1 PubMed evidence with an LLM.

This stage consumes the Stage 1 JSON, then:
1. validates whether PubMed abstract evidence matches the intended dataset
   variable and endpoint definitions;
2. canonicalizes retained article evidence into a controlled relation schema;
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

from kasurv.dataset_registry import dataset_names, stage2_definitions

STAGE1_DEFAULT = Path("results/stage1/adni_stage1.json")
OUTDIR = Path("results/stage2")
TEMPERATURE = 0.0
MAX_TOKENS = 4000
MAX_RETRIES = 3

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
RELATION_SYNONYMS = {
    "associated": "associated_with",
    "related_to": "associated_with",
    "related_with": "associated_with",
    "risk_factor": "risk_factor_for",
    "protective_factor": "protective_factor_for",
    "marker_of": "biomarker_of",
    "measures": "measure_of",
}
RELATION_INVERSES = {
    "affected_by": "affects",
    "measured_by": "measure_of",
}
POLARITY_ALIASES = {
    "supports": "support",
    "supportive": "support",
    "contradiction": "contradict",
    "contradicts": "contradict",
    "uncertain": "unclear",
    "unknown": "unclear",
}


class LLMClient:
    def __init__(self, provider: str, model: str, *, initial_usage: dict[str, Any] | None = None):
        self.provider = provider
        self.model = model
        self.usage = self._empty_usage()
        if initial_usage:
            for key, value in initial_usage.items():
                if key in self.usage and isinstance(self.usage[key], int):
                    try:
                        self.usage[key] = int(value)
                    except (TypeError, ValueError):
                        continue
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

    def _empty_usage(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS if self.provider == "anthropic" else None,
            "max_retries": MAX_RETRIES,
            "usage_scope": "stage2_llm_calls",
            "api_calls": 0,
            "successful_json_responses": 0,
            "failed_json_parse_attempts": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }

    @staticmethod
    def _usage_value(usage: Any, *names: str) -> int:
        for name in names:
            if isinstance(usage, dict):
                value = usage.get(name)
            else:
                value = getattr(usage, name, None)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
        return 0

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        input_tokens = self._usage_value(usage, "prompt_tokens", "input_tokens")
        output_tokens = self._usage_value(usage, "completion_tokens", "output_tokens")
        total_tokens = self._usage_value(usage, "total_tokens")
        if total_tokens <= 0 and (input_tokens > 0 or output_tokens > 0):
            total_tokens = input_tokens + output_tokens
        self.usage["input_tokens"] += input_tokens
        self.usage["output_tokens"] += output_tokens
        self.usage["total_tokens"] += total_tokens

    def usage_summary(self) -> dict[str, Any]:
        return dict(self.usage)

    def json_response(self, prompt: str) -> dict[str, Any]:
        last_error: Exception | None = None
        for _attempt in range(MAX_RETRIES):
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
            self.usage["api_calls"] += 1
            self._record_usage(response)
            try:
                parsed = parse_json_object(text)
                self.usage["successful_json_responses"] += 1
                return parsed
            except Exception as exc:
                self.usage["failed_json_parse_attempts"] += 1
                last_error = exc
        raise ValueError(f"LLM did not return valid JSON after {MAX_RETRIES} attempts") from last_error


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


def normalize_alias(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def build_concept_bank_indexes(dataset_defs: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_alias: dict[str, list[dict[str, Any]]] = {}
    for concept in dataset_defs.get("concept_bank", []):
        entry = {
            "id": concept["id"],
            "name": concept["name"],
            "type": concept["type"],
            "aliases": list(concept.get("aliases", [])),
        }
        by_id[entry["id"]] = entry
        alias_values = [entry["name"], *entry["aliases"], entry["id"]]
        for alias in alias_values:
            key = normalize_alias(alias)
            if not key:
                continue
            by_alias.setdefault(key, []).append(entry)
    return by_id, by_alias


def resolve_concept_candidate(
    dataset: str,
    raw_concept: dict[str, Any] | None,
    *,
    fallback_name: str,
    fallback_type: str,
    source: str,
    concept_bank_by_id: dict[str, dict[str, Any]],
    concept_bank_by_alias: dict[str, list[dict[str, Any]]],
    forced_id: str | None = None,
) -> dict[str, Any]:
    raw = raw_concept or {}
    raw_name = str(raw.get("name") or fallback_name).strip()
    raw_type = str(raw.get("type") or fallback_type).strip()
    raw_id = str(raw.get("id") or "").strip()

    resolved: dict[str, Any] | None = None
    resolution = "generated"

    if forced_id:
        resolved = concept_bank_by_id.get(forced_id)
        resolution = "forced_id"
    elif raw_id and raw_id in concept_bank_by_id:
        resolved = concept_bank_by_id[raw_id]
        resolution = "bank_id"
    elif raw_name:
        matches = concept_bank_by_alias.get(normalize_alias(raw_name), [])
        if raw_type:
            typed_matches = [entry for entry in matches if entry["type"] == raw_type]
            if typed_matches:
                matches = typed_matches
        if len(matches) == 1:
            resolved = matches[0]
            resolution = "bank_alias"

    if resolved is None:
        resolved = {
            "id": concept_node_id(dataset, raw_name or fallback_name, raw_type or fallback_type),
            "name": raw_name or fallback_name,
            "type": raw_type or fallback_type,
            "aliases": [],
        }

    return {
        "id": resolved["id"],
        "name": resolved["name"],
        "type": resolved["type"],
        "aliases": list(resolved.get("aliases", [])),
        "source": str(raw.get("source") or source),
        "surface_form": raw_name,
        "surface_type": raw_type,
        "resolution": resolution,
    }


def normalize_concept(
    dataset: str,
    concept: dict[str, Any] | None,
    *,
    fallback_name: str,
    fallback_type: str,
    source: str,
    concept_bank_by_id: dict[str, dict[str, Any]],
    concept_bank_by_alias: dict[str, list[dict[str, Any]]],
    forced_id: str | None = None,
) -> dict[str, Any]:
    return resolve_concept_candidate(
        dataset,
        concept,
        fallback_name=fallback_name,
        fallback_type=fallback_type,
        source=source,
        concept_bank_by_id=concept_bank_by_id,
        concept_bank_by_alias=concept_bank_by_alias,
        forced_id=forced_id,
    )


def normalize_bridge_concepts(
    dataset: str,
    values: Any,
    concept_bank_by_id: dict[str, dict[str, Any]],
    concept_bank_by_alias: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    bridges: list[dict[str, Any]] = []
    if not isinstance(values, list):
        return bridges
    for raw in values:
        if not isinstance(raw, dict):
            continue
        normalized_concept = resolve_concept_candidate(
            dataset,
            raw,
            fallback_name=str(raw.get("name", "")).strip(),
            fallback_type=str(raw.get("type", "biomedical_concept")).strip(),
            source="stage2_bridge_concept",
            concept_bank_by_id=concept_bank_by_id,
            concept_bank_by_alias=concept_bank_by_alias,
        )
        if not normalized_concept["name"]:
            continue
        feature_to_bridge = str(raw.get("feature_to_bridge_relation", "associated_with"))
        bridge_to_outcome = str(raw.get("bridge_to_outcome_relation", "associated_with"))
        try:
            feature_to_bridge_norm = validate_choice(feature_to_bridge, RELATION_TYPES, "feature_to_bridge_relation")
            bridge_to_outcome_norm = validate_choice(bridge_to_outcome, RELATION_TYPES, "bridge_to_outcome_relation")
        except ValueError:
            # Bridge concepts are optional auxiliary structure. If the decoded bridge relation
            # cannot be projected into the admissible ontology under the required direction,
            # we drop that bridge instead of forcing an invalid edge.
            continue
        bridges.append(
            {
                "id": normalized_concept["id"],
                "name": normalized_concept["name"],
                "type": normalized_concept["type"],
                "aliases": normalized_concept.get("aliases", []),
                "source": normalized_concept["source"],
                "surface_form": normalized_concept["surface_form"],
                "surface_type": normalized_concept["surface_type"],
                "resolution": normalized_concept["resolution"],
                "feature_to_bridge_relation": feature_to_bridge_norm,
                "bridge_to_outcome_relation": bridge_to_outcome_norm,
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
    pubmed_block = feature_record.get("pubmed_abstracts") or feature_record.get("pubmed_fallback") or {}
    articles = pubmed_block.get("articles", [])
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

Canonical feature concept to use if accepted:
{json.dumps({
    "id": feature_meta["canonical_concept_id"],
    "name": feature_meta["name"],
    "type": feature_meta["concept_type"],
    "aliases": feature_meta.get("aliases", []),
}, ensure_ascii=False, indent=2)}

Canonical outcome concept to use:
{json.dumps({
    "id": outcome["canonical_concept_id"],
    "name": outcome["name"],
    "type": outcome["concept_type"],
    "aliases": outcome.get("aliases", []),
}, ensure_ascii=False, indent=2)}

Top PubTator3 relation search papers:
{chr(10).join(paper_lines)}

Return one JSON object with exactly these keys:
{{
  "feature_match_decision": "accept" or "reject",
  "feature_match_reason": "short reason",
  "canonical_feature_concept": {{"id": "...", "name": "...", "type": "..."}},
  "canonical_outcome_concept": {{"id": "...", "name": "...", "type": "..."}},
  "paper_records": [
    {{
      "pmid": "...",
      "title": "...",
      "relation_type": one of {RELATION_TYPES},
      "polarity": one of {POLARITIES},
      "keep": true or false,
      "reason": "short reason",
      "population": "...",
      "endpoint": "...",
      "study_design": "...",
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
- If feature_match_decision is "accept", canonical_feature_concept must reproduce the provided canonical feature concept ID, name, and type exactly.
- canonical_outcome_concept must reproduce the provided canonical outcome concept ID, name, and type exactly.
- For APOE4, generic APOE is acceptable only if the paper clearly discusses APOE4, epsilon-4, carrier status, or APOE genotype in the snippet or title.
- relation_type must be chosen from the allowed list only.
- polarity means whether the paper supports relevance, contradicts relevance, or is unclear.
- keep should be true only when the paper is relevant to the intended feature and outcome meanings.
- population, endpoint, and study_design should be short extracted strings when recoverable; otherwise return an empty string.
- bridge_concepts should contain at most 2 intermediate canonical concepts that connect the feature concept to the outcome concept.
- If no intermediate concept is clearly justified, return an empty list for bridge_concepts.
""".strip()


FALLBACK_FEWSHOT = """
Example 1:
Input feature definition: participant biological sex, not sexual disease or sexual behavior
Input article title: Mechanisms of sex differences in Alzheimer's disease.
Output JSON:
{
  "canonical_feature_concept": {"id": "dataset:ADNI:concept:clinical_covariate:sex", "name": "sex", "type": "clinical_covariate"},
  "canonical_outcome_concept": {"id": "dataset:ADNI:concept:disease:alzheimer_s_disease", "name": "Alzheimer's disease", "type": "disease"},
  "paper_records": [
    {
      "pmid": "EXAMPLE1",
      "title": "Mechanisms of sex differences in Alzheimer's disease.",
      "feature_to_concept_relation": "demographic_attribute",
      "relation_type": "associated_with",
      "polarity": "support",
      "keep": true,
      "reason": "Article discusses sex differences in Alzheimer's disease.",
      "population": "",
      "endpoint": "Alzheimer's disease",
      "study_design": "",
      "bridge_concepts": []
    }
  ]
}

Example 2:
Input feature definition: FDG-PET cerebral glucose metabolism imaging biomarker, not a gene named fdg
Input article title: Cerebral glucose metabolism in Alzheimer's disease.
Output JSON:
{
  "canonical_feature_concept": {"id": "dataset:ADNI:concept:imaging_biomarker:fdg", "name": "FDG", "type": "imaging_biomarker"},
  "canonical_outcome_concept": {"id": "dataset:ADNI:concept:disease:alzheimer_s_disease", "name": "Alzheimer's disease", "type": "disease"},
  "paper_records": [
    {
      "pmid": "EXAMPLE2",
      "title": "Cerebral glucose metabolism in Alzheimer's disease.",
      "feature_to_concept_relation": "measures",
      "relation_type": "biomarker_of",
      "polarity": "support",
      "keep": true,
      "reason": "Article uses FDG-PET as an Alzheimer's disease biomarker.",
      "population": "",
      "endpoint": "Alzheimer's disease",
      "study_design": "",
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
You are canonicalizing PubMed abstract evidence into a fixed biomedical relation schema.

{FALLBACK_FEWSHOT}

Dataset: {dataset}
Outcome name: {outcome['name']}
Outcome definition: {outcome['definition']}
Feature key: {feature_key}
Feature name: {feature_meta['name']}
Feature definition: {feature_meta['definition']}
Expected feature concept type: {feature_meta['concept_type']}
Expected feature-to-concept relation: {feature_meta['feature_to_concept_relation']}

Canonical feature concept to use:
{json.dumps({
    "id": feature_meta["canonical_concept_id"],
    "name": feature_meta["name"],
    "type": feature_meta["concept_type"],
    "aliases": feature_meta.get("aliases", []),
}, ensure_ascii=False, indent=2)}

Canonical outcome concept to use:
{json.dumps({
    "id": outcome["canonical_concept_id"],
    "name": outcome["name"],
    "type": outcome["concept_type"],
    "aliases": outcome.get("aliases", []),
}, ensure_ascii=False, indent=2)}

PubMed articles:
{chr(10).join(paper_lines)}

Return one JSON object with exactly these keys:
{{
  "canonical_feature_concept": {{"id": "...", "name": "...", "type": "..."}},
  "canonical_outcome_concept": {{"id": "...", "name": "...", "type": "..."}},
  "paper_records": [
    {{
      "pmid": "...",
      "title": "...",
      "feature_to_concept_relation": "...",
      "relation_type": one of {RELATION_TYPES},
      "polarity": one of {POLARITIES},
      "keep": true or false,
      "reason": "short reason",
      "population": "...",
      "endpoint": "...",
      "study_design": "...",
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
- canonical_feature_concept must reproduce the provided canonical feature concept ID, name, and type exactly.
- canonical_outcome_concept must reproduce the provided canonical outcome concept ID, name, and type exactly.
- feature_to_concept_relation should usually be one of: measures, demographic_attribute, is_variant_of.
- relation_type must be chosen from the allowed list only.
- polarity means whether the paper supports relevance, contradicts relevance, or is unclear.
- keep should be true only if the article is about the intended feature meaning and the intended outcome.
- population, endpoint, and study_design should be short extracted strings when recoverable; otherwise return an empty string.
- bridge_concepts should contain at most 2 intermediate canonical concepts that connect the feature concept to the outcome concept.
- If no intermediate concept is clearly justified, return an empty list for bridge_concepts.
""".strip()


def validate_choice(value: str, allowed: list[str], field: str) -> str:
    raw = str(value).strip()
    if raw in allowed:
        return raw
    lowered = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    if allowed == RELATION_TYPES:
        canonical = RELATION_SYNONYMS.get(lowered)
        if canonical in allowed:
            return canonical
        inverse_target = RELATION_INVERSES.get(lowered)
        if inverse_target is not None:
            raise ValueError(f"Direction-incompatible inverse {field}: {value}")
    if allowed == POLARITIES:
        canonical = POLARITY_ALIASES.get(lowered)
        if canonical in allowed:
            return canonical
    raise ValueError(f"Invalid {field}: {value}")


def normalize_paper_record(
    dataset: str,
    record: dict[str, Any],
    source: str,
    concept_bank_by_id: dict[str, dict[str, Any]],
    concept_bank_by_alias: dict[str, list[dict[str, Any]]],
    default_feature_to_concept: str | None = None,
) -> dict[str, Any]:
    keep = bool(record.get("keep", False))
    reason = str(record.get("reason", ""))
    try:
        relation_type = validate_choice(str(record.get("relation_type", "associated_with")), RELATION_TYPES, "relation_type")
    except ValueError:
        relation_type = "associated_with"
        keep = False
        reason = f"{reason}; invalid_relation_type".strip("; ").strip()
    try:
        polarity = validate_choice(str(record.get("polarity", "unclear")), POLARITIES, "polarity")
    except ValueError:
        polarity = "unclear"
        keep = False
        reason = f"{reason}; invalid_polarity".strip("; ").strip()
    normalized = {
        "pmid": str(record.get("pmid", "")),
        "title": str(record.get("title", "")),
        "source": source,
        "feature_to_concept_relation": str(record.get("feature_to_concept_relation") or default_feature_to_concept or ""),
        "relation_type": relation_type,
        "polarity": polarity,
        "keep": keep,
        "reason": reason,
        "population": str(record.get("population", "")).strip(),
        "endpoint": str(record.get("endpoint", "")).strip(),
        "study_design": str(record.get("study_design", "")).strip(),
        "bridge_concepts": [],
    }
    normalized["bridge_concepts"] = normalize_bridge_concepts(
        dataset,
        record.get("bridge_concepts", []),
        concept_bank_by_id,
        concept_bank_by_alias,
    )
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
    feature_included = feature_match_decision == "accept" and support > 0 and not (support > 0 and contradict > 0)
    exclusion_reason = None
    if feature_match_decision != "accept":
        exclusion_reason = "feature_entity_rejected"
    elif support <= 0:
        exclusion_reason = "no_supporting_literature"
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
                "aliases": bridge.get("aliases", []),
                "surface_form": bridge.get("surface_form", ""),
                "surface_type": bridge.get("surface_type", ""),
                "resolution": bridge.get("resolution", ""),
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
                "population": record.get("population", ""),
                "endpoint": record.get("endpoint", ""),
                "study_design": record.get("study_design", ""),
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


def process_feature(
    llm: LLMClient,
    dataset: str,
    outcome: dict[str, Any],
    feature_key: str,
    feature_meta: dict[str, Any],
    feature_record: dict[str, Any],
    concept_bank_by_id: dict[str, dict[str, Any]],
    concept_bank_by_alias: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    pubmed_block = feature_record.get("pubmed_abstracts") or feature_record.get("pubmed_fallback") or {}
    if pubmed_block.get("used", False):
        route = "pubmed_abstract"
        prompt = build_pubmed_canonicalization_prompt(dataset, outcome, feature_key, feature_meta, feature_record)
        response = llm.json_response(prompt)
        feature_match_decision = "accept"
        feature_match_reason = "PubMed abstract canonicalization used"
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
        concept_bank_by_id=concept_bank_by_id,
        concept_bank_by_alias=concept_bank_by_alias,
        forced_id=feature_meta.get("canonical_concept_id"),
    )
    canonical_outcome = normalize_concept(
        dataset,
        response.get("canonical_outcome_concept"),
        fallback_name=outcome["name"],
        fallback_type=outcome["concept_type"],
        source=route,
        concept_bank_by_id=concept_bank_by_id,
        concept_bank_by_alias=concept_bank_by_alias,
        forced_id=outcome.get("canonical_concept_id"),
    )
    raw_records = response.get("paper_records", [])
    paper_records = [
        normalize_paper_record(
            dataset,
            record,
            route,
            concept_bank_by_id,
            concept_bank_by_alias,
            default_feature_to_concept,
        )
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


def build_stage2_bundle(
    stage1: dict[str, Any],
    provider: str,
    model: str,
    stage1_source: Path,
    *,
    existing_payload: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    dataset = stage1["dataset"]
    dataset_defs = stage2_definitions(dataset, stage1.get("data_path"))
    initial_usage = (existing_payload or {}).get("llm_usage") if isinstance(existing_payload, dict) else None
    llm = LLMClient(provider=provider, model=model, initial_usage=initial_usage if isinstance(initial_usage, dict) else None)
    concept_bank_by_id, concept_bank_by_alias = build_concept_bank_indexes(dataset_defs)

    outcome = {
        "name": dataset_defs["outcome"]["name"],
        "definition": dataset_defs["outcome"]["definition"],
        "concept_type": dataset_defs["outcome"]["concept_type"],
        "canonical_concept_id": dataset_defs["outcome"]["canonical_concept_id"],
        "aliases": dataset_defs["outcome"].get("aliases", []),
        "selected": stage1["outcome"].get("selected"),
    }

    features = {}
    if (
        existing_payload
        and existing_payload.get("dataset") == dataset
        and existing_payload.get("provider") == provider
        and existing_payload.get("model") == model
        and isinstance(existing_payload.get("features"), dict)
    ):
        features = dict(existing_payload["features"])
    feature_items = list(stage1["features"].items())
    payload = {
        "dataset": dataset,
        "provider": provider,
        "model": model,
        "schema_version": "stage2_claim_graph_v2",
        "stage1_source": str(stage1_source),
        "outcome": outcome,
        "features": features,
        "llm_usage": llm.usage_summary(),
    }
    for feature_key, feature_record in tqdm(feature_items, desc=f"Stage 2 [{dataset}]", unit="feature"):
        if feature_key in features:
            continue
        feature_meta = dataset_defs["features"][feature_key]
        features[feature_key] = process_feature(
            llm,
            dataset,
            outcome,
            feature_key,
            feature_meta,
            feature_record,
            concept_bank_by_id,
            concept_bank_by_alias,
        )
        payload["llm_usage"] = llm.usage_summary()
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    payload["llm_usage"] = llm.usage_summary()
    return payload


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
