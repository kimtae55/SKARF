"""Stage 1 retrieval for KASurv.

This module implements the current Stage 1 pipeline described in the proposal:
1. query PubTator3 first for entity resolution and relation search;
2. if PubTator3 returns no useful entity or no useful relation signal, fall back
   to PubMed search and abstract retrieval.

Example:
    python src/stage1.py --dataset ADNI
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

PUBTATOR_AUTOCOMPLETE_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/entity/autocomplete/"
PUBTATOR_RELATIONS_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/relations"
PUBTATOR_SEARCH_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/search/"
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TIMEOUT = 60
USER_AGENT = "KASurv-stage1/1.0"
OUTDIR = Path("results/stage1")

DATASETS = {
    "ADNI": {
        "outcome": {"name": "Alzheimer's disease", "concept": "disease"},
        "features": {
            "apoe4": {"name": "APOE4", "concept": "gene"},
            "age": {"name": "age", "concept": None},
            "sex": {"name": "sex", "concept": None},
            "fdg": {"name": "FDG", "concept": None},
            "education": {"name": "education", "concept": None},
        },
    },
}


def get_json(url: str, **params: Any) -> Any:
    response = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def get_text(url: str, **params: Any) -> str:
    response = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    response.raise_for_status()
    return response.text


def as_list(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "data", "items", "entities", "relations", "hits"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    return []


def first_nonempty(record: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def autocomplete_entity(query: str, concept: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"query": query, "limit": limit}
    if concept:
        params["concept"] = concept
    return as_list(get_json(PUBTATOR_AUTOCOMPLETE_URL, **params))


def normalize_candidate(raw: dict[str, Any], query: str) -> dict[str, Any]:
    return {
        "query": query,
        "id": first_nonempty(raw, "_id", "id", "identifier", "entityId", "uid"),
        "name": first_nonempty(raw, "name", "text", "label", "term", "entity") or query,
        "concept": first_nonempty(raw, "biotype", "concept", "type", "bioconcept", "category"),
        "raw": raw,
    }


def pick_best_candidate(candidates: list[dict[str, Any]], query: str, concept: str | None) -> dict[str, Any] | None:
    if not candidates:
        return None
    normalized = [normalize_candidate(c, query) for c in candidates if isinstance(c, dict)]
    if not normalized:
        return None

    query_lower = query.lower()
    if concept:
        concept_lower = concept.lower()
        for candidate in normalized:
            if str(candidate["name"]).lower() == query_lower and str(candidate["concept"] or "").lower() == concept_lower:
                return candidate
        for candidate in normalized:
            if str(candidate["concept"] or "").lower() == concept_lower:
                return candidate
    for candidate in normalized:
        if str(candidate["name"]).lower() == query_lower:
            return candidate
    return normalized[0]


def relation_token(candidate: dict[str, Any]) -> str:
    candidate_id = candidate.get("id")
    if isinstance(candidate_id, str) and candidate_id.startswith("@"):
        return candidate_id
    raw = candidate.get("raw", {})
    for key in ("token", "searchTerm", "entityToken"):
        value = raw.get(key)
        if isinstance(value, str) and value.startswith("@"):
            return value

    concept = str(candidate.get("concept") or "ANY").upper()
    name = re.sub(r"[^A-Za-z0-9]+", "_", str(candidate.get("name") or "UNKNOWN")).strip("_").upper()
    return f"@{concept}_{name}"


def direct_relations(e1: str, relation_type: str = "ANY", e2: str | None = None) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"e1": e1, "type": relation_type}
    if e2:
        params["e2"] = e2
    return as_list(get_json(PUBTATOR_RELATIONS_URL, **params))


def relation_search(feature_token: str, outcome_token: str, relation_type: str = "ANY") -> tuple[str, Any]:
    query = f"relations:{relation_type}|{outcome_token}|{feature_token}"
    result = get_json(PUBTATOR_SEARCH_URL, text=query)
    return query, result


def has_useful_pubtator_signal(selected_feature: dict[str, Any] | None, selected_outcome: dict[str, Any] | None, direct: list[dict[str, Any]], search_result: Any) -> bool:
    if not selected_feature or not selected_outcome:
        return False
    if direct:
        return True
    return len(as_list(search_result)) > 0


def pubmed_search(feature: str, outcome: str, retmax: int = 20) -> list[str]:
    query = f'({feature}[Title/Abstract]) AND ({outcome}[Title/Abstract])'
    payload = get_json(
        PUBMED_ESEARCH_URL,
        db="pubmed",
        term=query,
        retmode="json",
        retmax=retmax,
        sort="relevance",
    )
    return payload.get("esearchresult", {}).get("idlist", [])


def pubmed_fetch_abstracts(pmids: list[str]) -> list[dict[str, str]]:
    if not pmids:
        return []
    xml_text = get_text(PUBMED_EFETCH_URL, db="pubmed", id=",".join(pmids), retmode="xml")
    root = ET.fromstring(xml_text)
    records: list[dict[str, str]] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID", default="").strip()
        title_parts = []
        for node in article.findall(".//ArticleTitle"):
            text = "".join(node.itertext()).strip()
            if text:
                title_parts.append(text)
        title = " ".join(title_parts).strip()
        abstract_parts = []
        for node in article.findall(".//Abstract/AbstractText"):
            label = node.attrib.get("Label")
            text = "".join(node.itertext()).strip()
            if text:
                abstract_parts.append(f"{label}: {text}" if label else text)
        records.append({"pmid": pmid, "title": title, "abstract": "\n".join(abstract_parts)})
    return records


def build_feature_bundle(dataset: str, feature_key: str, autocomplete_limit: int = 10, pubmed_retmax: int = 20) -> dict[str, Any]:
    cfg = DATASETS[dataset]
    feature_cfg = cfg["features"][feature_key]
    outcome_cfg = cfg["outcome"]

    feature_candidates_raw = autocomplete_entity(feature_cfg["name"], feature_cfg.get("concept"), autocomplete_limit)
    outcome_candidates_raw = autocomplete_entity(outcome_cfg["name"], outcome_cfg.get("concept"), autocomplete_limit)
    feature_candidates = [normalize_candidate(c, feature_cfg["name"]) for c in feature_candidates_raw if isinstance(c, dict)]
    outcome_candidates = [normalize_candidate(c, outcome_cfg["name"]) for c in outcome_candidates_raw if isinstance(c, dict)]

    selected_feature = pick_best_candidate(feature_candidates_raw, feature_cfg["name"], feature_cfg.get("concept"))
    selected_outcome = pick_best_candidate(outcome_candidates_raw, outcome_cfg["name"], outcome_cfg.get("concept"))

    feature_token = relation_token(selected_feature) if selected_feature else None
    outcome_token = relation_token(selected_outcome) if selected_outcome else None

    direct = []
    relation_query = None
    relation_result = []
    if selected_feature and selected_feature.get("id"):
        direct = direct_relations(
            str(selected_feature["id"]),
            "ANY",
            str(outcome_cfg.get("concept", "ANY")).upper(),
        )
    if feature_token and outcome_token:
        relation_query, relation_result = relation_search(feature_token, outcome_token, "ANY")

    use_pubmed_fallback = not has_useful_pubtator_signal(selected_feature, selected_outcome, direct, relation_result)
    fallback_pmids: list[str] = []
    fallback_articles: list[dict[str, str]] = []
    if use_pubmed_fallback:
        fallback_pmids = pubmed_search(feature_cfg["name"], outcome_cfg["name"], retmax=pubmed_retmax)
        fallback_articles = pubmed_fetch_abstracts(fallback_pmids)

    return {
        "feature": {
            "key": feature_key,
            "query": feature_cfg["name"],
            "concept": feature_cfg.get("concept"),
            "selected": selected_feature,
            "candidates": feature_candidates,
            "relation_token": feature_token,
        },
        "pubtator3": {
            "relation_type": "ANY",
            "direct_relations": direct,
            "relation_query": relation_query,
            "relation_search_results": relation_result,
        },
        "pubmed_fallback": {
            "used": use_pubmed_fallback,
            "pmids": fallback_pmids,
            "articles": fallback_articles,
        },
    }

def build_stage1_bundle(dataset: str = "ADNI", autocomplete_limit: int = 10, pubmed_retmax: int = 20) -> dict[str, Any]:
    cfg = DATASETS[dataset]
    outcome_cfg = cfg["outcome"]
    outcome_candidates_raw = autocomplete_entity(outcome_cfg["name"], outcome_cfg.get("concept"), autocomplete_limit)
    outcome_candidates = [normalize_candidate(c, outcome_cfg["name"]) for c in outcome_candidates_raw if isinstance(c, dict)]
    selected_outcome = pick_best_candidate(outcome_candidates_raw, outcome_cfg["name"], outcome_cfg.get("concept"))

    features = {}
    for feature_key in cfg["features"]:
        features[feature_key] = build_feature_bundle(dataset, feature_key, autocomplete_limit, pubmed_retmax)

    return {
        "dataset": dataset,
        "outcome": {
            "query": outcome_cfg["name"],
            "concept": outcome_cfg.get("concept"),
            "selected": selected_outcome,
            "candidates": outcome_candidates,
            "relation_token": relation_token(selected_outcome) if selected_outcome else None,
        },
        "features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 PubTator3 retrieval with PubMed fallback.")
    parser.add_argument("--dataset", default="ADNI", choices=sorted(DATASETS))
    parser.add_argument("--autocomplete-limit", type=int, default=10)
    parser.add_argument("--pubmed-retmax", type=int, default=20)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    payload = build_stage1_bundle(
        dataset=args.dataset,
        autocomplete_limit=args.autocomplete_limit,
        pubmed_retmax=args.pubmed_retmax,
    )

    if args.out:
        outpath = Path(args.out)
    else:
        OUTDIR.mkdir(parents=True, exist_ok=True)
        outpath = OUTDIR / f"{args.dataset.lower()}_stage1.json"
    outpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(outpath)


if __name__ == "__main__":
    main()
