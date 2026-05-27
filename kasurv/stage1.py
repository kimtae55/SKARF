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
import os
import re
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests
from tqdm.auto import tqdm

from kasurv.dataset_registry import dataset_names, stage1_dataset

PUBTATOR_AUTOCOMPLETE_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/entity/autocomplete/"
PUBTATOR_RELATIONS_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/relations"
PUBTATOR_SEARCH_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/search/"
PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TIMEOUT = 60
USER_AGENT = "KASurv-stage1/1.0"
OUTDIR = Path("results/stage1")
MAX_RETRIES = 6
BASE_BACKOFF = 1.5
PUBMED_EFETCH_BATCH_SIZE = 10
NCBI_API_KEY = os.environ.get("NCBI_API_KEY")
NCBI_EMAIL = os.environ.get("NCBI_EMAIL")

def _request(url: str, expect_json: bool, **params: Any) -> Any:
    request_params = dict(params)
    if "eutils.ncbi.nlm.nih.gov" in url:
        if NCBI_API_KEY:
            request_params.setdefault("api_key", NCBI_API_KEY)
        if NCBI_EMAIL:
            request_params.setdefault("email", NCBI_EMAIL)

    headers = {"User-Agent": USER_AGENT}
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, params=request_params, headers=headers, timeout=TIMEOUT)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                sleep_s = float(retry_after) if retry_after else BASE_BACKOFF * (2**attempt)
                time.sleep(min(sleep_s, 60.0))
                continue
            response.raise_for_status()
            return response.json() if expect_json else response.text
        except requests.exceptions.HTTPError as exc:
            last_error = exc
            status = exc.response.status_code if exc.response is not None else None
            if status == 429 and attempt < MAX_RETRIES - 1:
                retry_after = exc.response.headers.get("Retry-After") if exc.response is not None else None
                sleep_s = float(retry_after) if retry_after else BASE_BACKOFF * (2**attempt)
                time.sleep(min(sleep_s, 60.0))
                continue
            raise
        except requests.exceptions.RequestException as exc:
            last_error = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(min(BASE_BACKOFF * (2**attempt), 30.0))
                continue
            raise
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Request failed for {url}")


def get_json(url: str, **params: Any) -> Any:
    return _request(url, expect_json=True, **params)


def get_text(url: str, **params: Any) -> str:
    return _request(url, expect_json=False, **params)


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
    try:
        return as_list(get_json(PUBTATOR_AUTOCOMPLETE_URL, **params))
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in {400, 404, 429, 500, 502, 503, 504}:
            warnings.warn(
                f"PubTator autocomplete failed for query={query!r}, concept={concept!r} with HTTP {status}. Continuing without autocomplete candidates for this term.",
                RuntimeWarning,
            )
            return []
        raise
    except requests.exceptions.RequestException as exc:
        warnings.warn(
            f"PubTator autocomplete failed for query={query!r}, concept={concept!r}: {type(exc).__name__}: {exc}. Continuing without autocomplete candidates for this term.",
            RuntimeWarning,
        )
        return []


def dedupe_terms(values: list[str | None]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if not value:
            continue
        text = str(value).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _queryable_definition(value: str | None, *, max_words: int = 8, max_chars: int = 80) -> str | None:
    if not value:
        return None
    text = " ".join(str(value).strip().split())
    if not text:
        return None
    words = text.split()
    if len(words) <= max_words and len(text) <= max_chars:
        return text
    return None


def entity_query_terms(cfg: dict[str, Any]) -> list[str]:
    values: list[str | None] = []
    values.extend(cfg.get("aliases", []) or [])
    values.append(cfg.get("name"))
    definition_term = _queryable_definition(cfg.get("definition"))
    if definition_term:
        values.append(definition_term)
    terms = dedupe_terms(values)
    return sorted(
        terms,
        key=lambda text: (
            0 if len(str(text).split()) > 1 else 1,
            -len(str(text)),
            str(text).lower(),
        ),
    )


def pick_best_candidate_from_terms(query_terms: list[str], concept: str | None, limit: int = 10) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None]:
    aggregated: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_query: str | None = None
    for term in query_terms:
        raw_candidates = autocomplete_entity(term, concept, limit)
        normalized = [normalize_candidate(c, term) for c in raw_candidates if isinstance(c, dict)]
        aggregated.extend(normalized)
        candidate = pick_best_candidate(raw_candidates, term, concept)
        if candidate is not None:
            selected = candidate
            selected_query = term
            break
    return aggregated, selected, selected_query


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
    try:
        return as_list(get_json(PUBTATOR_RELATIONS_URL, **params))
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in {400, 404, 429, 500, 502, 503, 504}:
            warnings.warn(
                f"PubTator relations lookup failed for e1={e1!r}, e2={e2!r}, type={relation_type!r} with HTTP {status}. Continuing without direct relation hits.",
                RuntimeWarning,
            )
            return []
        raise
    except requests.exceptions.RequestException as exc:
        warnings.warn(
            f"PubTator relations lookup failed for e1={e1!r}, e2={e2!r}, type={relation_type!r}: {type(exc).__name__}: {exc}. Continuing without direct relation hits.",
            RuntimeWarning,
        )
        return []


def relation_search(feature_token: str, outcome_token: str, relation_type: str = "ANY") -> tuple[str, Any]:
    query = f"relations:{relation_type}|{outcome_token}|{feature_token}"
    try:
        result = get_json(PUBTATOR_SEARCH_URL, text=query)
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in {400, 404, 429, 500, 502, 503, 504}:
            warnings.warn(
                f"PubTator relation search failed for query={query!r} with HTTP {status}. Continuing without relation-search hits.",
                RuntimeWarning,
            )
            result = []
        else:
            raise
    except requests.exceptions.RequestException as exc:
        warnings.warn(
            f"PubTator relation search failed for query={query!r}: {type(exc).__name__}: {exc}. Continuing without relation-search hits.",
            RuntimeWarning,
        )
        result = []
    return query, result


def has_useful_pubtator_signal(selected_feature: dict[str, Any] | None, selected_outcome: dict[str, Any] | None, direct: list[dict[str, Any]], search_result: Any) -> bool:
    if not selected_feature or not selected_outcome:
        return False
    if direct:
        return True
    return len(as_list(search_result)) > 0


def _pubmed_or_clause(terms: list[str], limit: int = 6) -> str:
    kept = []
    for term in dedupe_terms(terms)[:limit]:
        safe = term.replace('"', "")
        kept.append(f'"{safe}"[Title/Abstract]')
    return " OR ".join(kept)


def pubmed_search(feature_terms: list[str], outcome_terms: list[str], retmax: int = 20) -> tuple[str, list[str]]:
    feature_clause = _pubmed_or_clause(feature_terms)
    outcome_clause = _pubmed_or_clause(outcome_terms)
    if not feature_clause or not outcome_clause:
        return "", []
    query = f"({feature_clause}) AND ({outcome_clause})"
    payload = get_json(
        PUBMED_ESEARCH_URL,
        db="pubmed",
        term=query,
        retmode="json",
        retmax=retmax,
        sort="relevance",
    )
    return query, payload.get("esearchresult", {}).get("idlist", [])


def _parse_pubmed_articles(xml_text: str) -> list[dict[str, str]]:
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


def _pubmed_fetch_batch(pmids: list[str]) -> list[dict[str, str]]:
    if not pmids:
        return []
    try:
        xml_text = get_text(PUBMED_EFETCH_URL, db="pubmed", id=",".join(pmids), retmode="xml")
        return _parse_pubmed_articles(xml_text)
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 429:
            warnings.warn(
                f"PubMed efetch rate-limited for PMID batch {pmids[:5]}. Continuing with empty fallback abstracts.",
                RuntimeWarning,
            )
            return []
        if status in {500, 502, 503, 504}:
            if len(pmids) == 1:
                warnings.warn(
                    f"PubMed efetch failed for PMID {pmids[0]} with HTTP {status}. Skipping this article.",
                    RuntimeWarning,
                )
                return []
            mid = max(1, len(pmids) // 2)
            warnings.warn(
                f"PubMed efetch failed for PMID batch {pmids[:5]} with HTTP {status}. Retrying in smaller batches.",
                RuntimeWarning,
            )
            return _pubmed_fetch_batch(pmids[:mid]) + _pubmed_fetch_batch(pmids[mid:])
        raise
    except ET.ParseError:
        if len(pmids) == 1:
            warnings.warn(
                f"PubMed efetch returned malformed XML for PMID {pmids[0]}. Skipping this article.",
                RuntimeWarning,
            )
            return []
        mid = max(1, len(pmids) // 2)
        warnings.warn(
            f"PubMed efetch returned malformed XML for PMID batch {pmids[:5]}. Retrying in smaller batches.",
            RuntimeWarning,
        )
        return _pubmed_fetch_batch(pmids[:mid]) + _pubmed_fetch_batch(pmids[mid:])


def pubmed_fetch_abstracts(pmids: list[str]) -> list[dict[str, str]]:
    if not pmids:
        return []
    records: list[dict[str, str]] = []
    for start in range(0, len(pmids), PUBMED_EFETCH_BATCH_SIZE):
        batch = pmids[start : start + PUBMED_EFETCH_BATCH_SIZE]
        records.extend(_pubmed_fetch_batch(batch))
    return records


def build_feature_bundle(
    dataset: str,
    cfg: dict[str, Any],
    feature_key: str,
    autocomplete_limit: int = 10,
    pubmed_retmax: int = 20,
) -> dict[str, Any]:
    feature_cfg = cfg["features"][feature_key]
    outcome_cfg = cfg["outcome"]
    feature_terms = entity_query_terms(feature_cfg)
    outcome_terms = entity_query_terms(outcome_cfg)
    feature_candidates, selected_feature, selected_feature_query = pick_best_candidate_from_terms(
        feature_terms,
        feature_cfg.get("concept"),
        autocomplete_limit,
    )
    outcome_candidates, selected_outcome, selected_outcome_query = pick_best_candidate_from_terms(
        outcome_terms,
        outcome_cfg.get("concept"),
        autocomplete_limit,
    )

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
    fallback_query = None
    if use_pubmed_fallback:
        fallback_query, fallback_pmids = pubmed_search(feature_terms, outcome_terms, retmax=pubmed_retmax)
        fallback_articles = pubmed_fetch_abstracts(fallback_pmids)

    return {
        "feature": {
            "key": feature_key,
            "query": feature_cfg["name"],
            "concept": feature_cfg.get("concept"),
            "definition": feature_cfg.get("definition"),
            "aliases": list(feature_cfg.get("aliases", [])),
            "query_terms": feature_terms,
            "selected": selected_feature,
            "candidates": feature_candidates,
            "relation_token": feature_token,
            "selected_query": selected_feature_query,
        },
        "pubtator3": {
            "relation_type": "ANY",
            "direct_relations": direct,
            "relation_query": relation_query,
            "relation_search_results": relation_result,
        },
        "pubmed_fallback": {
            "used": use_pubmed_fallback,
            "query": fallback_query,
            "pmids": fallback_pmids,
            "articles": fallback_articles,
        },
    }

def build_stage1_bundle(
    dataset: str = "ADNI",
    autocomplete_limit: int = 10,
    pubmed_retmax: int = 20,
    csv_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    dataset = str(dataset).upper()
    cfg = stage1_dataset(dataset, csv_path)
    outcome_cfg = cfg["outcome"]
    outcome_terms = entity_query_terms(outcome_cfg)
    outcome_candidates, selected_outcome, selected_outcome_query = pick_best_candidate_from_terms(
        outcome_terms,
        outcome_cfg.get("concept"),
        autocomplete_limit,
    )

    features = {}
    selected_keys = list(cfg["features"])
    for feature_key in tqdm(selected_keys, desc=f"Stage 1 [{dataset}]", unit="feature"):
        features[feature_key] = build_feature_bundle(dataset, cfg, feature_key, autocomplete_limit, pubmed_retmax)

    return {
        "dataset": dataset,
        "data_path": str(Path(csv_path).resolve()) if csv_path else None,
        "feature_keys": selected_keys,
        "outcome": {
            "query": outcome_cfg["name"],
            "concept": outcome_cfg.get("concept"),
            "definition": outcome_cfg.get("definition"),
            "aliases": list(outcome_cfg.get("aliases", [])),
            "query_terms": outcome_terms,
            "selected": selected_outcome,
            "candidates": outcome_candidates,
            "relation_token": relation_token(selected_outcome) if selected_outcome else None,
            "selected_query": selected_outcome_query,
        },
        "features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 PubTator3 retrieval with PubMed fallback.")
    parser.add_argument("--dataset", default="ADNI", choices=dataset_names())
    parser.add_argument("--autocomplete-limit", type=int, default=10)
    parser.add_argument("--pubmed-retmax", type=int, default=20)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    payload = build_stage1_bundle(
        dataset=args.dataset,
        autocomplete_limit=args.autocomplete_limit,
        pubmed_retmax=args.pubmed_retmax,
        csv_path=args.data_path,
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
