"""PubMed retrieval for dataset features and their survival endpoint.

Dataset metadata supplies feature and outcome aliases. Queries progress from
endpoint-specific to broader feature terms, retain PMID provenance, and can
exclude cohort-referencing or out-of-date publications before verification.
The public entry point is ``skarf.build``; the stage CLI remains available as
``python -m skarf.pubmed``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests
from tqdm.auto import tqdm

from skarf.dataset_registry import dataset_names, stage1_dataset
from skarf.filters import LiteratureFilter, publication_date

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
FAST_PUBMED_EFETCH_BATCH_SIZE = 100
NCBI_API_KEY = os.environ.get("NCBI_API_KEY")
NCBI_EMAIL = os.environ.get("NCBI_EMAIL")
NCBI_MIN_INTERVAL_SECONDS = 0.38 if not NCBI_API_KEY else 0.11
_ncbi_request_lock = threading.Lock()
_last_ncbi_request_at = 0.0


def _wait_for_ncbi_slot() -> None:
    global _last_ncbi_request_at
    with _ncbi_request_lock:
        now = time.monotonic()
        remaining = NCBI_MIN_INTERVAL_SECONDS - (now - _last_ncbi_request_at)
        if remaining > 0:
            time.sleep(remaining)
        _last_ncbi_request_at = time.monotonic()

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
            if "eutils.ncbi.nlm.nih.gov" in url:
                _wait_for_ncbi_slot()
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
    values.append(cfg.get("name"))
    values.extend(cfg.get("aliases", []) or [])
    display_name = cfg.get("display_name")
    if display_name:
        values.append(display_name)
    for value in list(values):
        if value and "_" in str(value):
            values.append(str(value).replace("_", " "))
    definition_term = _queryable_definition(cfg.get("definition"))
    if definition_term:
        values.append(definition_term)
    terms = dedupe_terms(values)

    def priority(text: str) -> tuple[int, int, str]:
        lower = str(text).lower()
        if any(key in lower for key in ("survival", "prognosis", "outcome", "mortality", "recurrence", "metastasis")):
            bucket = 0
        elif "breast cancer" in lower:
            bucket = 1
        elif len(str(text).split()) <= 4:
            bucket = 2
        else:
            bucket = 3
        return (bucket, len(str(text)), lower)

    return sorted(
        terms,
        key=priority,
    )


def synthetic_candidate(cfg: dict[str, Any], query: str | None = None) -> dict[str, Any]:
    name = str(cfg.get("name") or query or "").strip()
    concept = cfg.get("concept") or "biomedical_concept"
    return {
        "query": query or name,
        "id": None,
        "name": name,
        "concept": concept,
        "raw": {"source": "dataset_metadata"},
    }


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


def endpoint_query_terms(dataset: str, outcome_cfg: dict[str, Any]) -> list[str]:
    dataset = str(dataset).upper()
    base = entity_query_terms(outcome_cfg)
    if dataset == "ADNI":
        extra = [
            "Alzheimer disease",
            "Alzheimer's disease",
            "dementia",
            "cognitive decline",
            "disease progression",
            "conversion",
            "prognosis",
        ]
    elif dataset in {"METABRIC", "NKI70", "TCGA"}:
        extra = [
            "breast cancer",
            "breast neoplasms",
            "prognosis",
            "survival",
            "overall survival",
            "mortality",
            "recurrence",
            "metastasis",
            "disease-free survival",
        ]
    else:
        extra = ["survival", "prognosis", "mortality", "recurrence", "progression"]
    return dedupe_terms([*base, *extra])


def disease_query_terms(dataset: str, outcome_cfg: dict[str, Any]) -> list[str]:
    dataset = str(dataset).upper()
    if dataset == "ADNI":
        return ["Alzheimer disease", "Alzheimer's disease", "dementia"]
    if dataset in {"METABRIC", "NKI70", "TCGA"}:
        return ["breast cancer", "breast neoplasms", "BRCA"]
    return entity_query_terms(outcome_cfg)[:4]


def _pubmed_query(query: str, retmax: int, literature_filter: LiteratureFilter | None = None) -> list[str]:
    date_params = literature_filter.esearch_date_params() if literature_filter else {}
    payload = get_json(
        PUBMED_ESEARCH_URL,
        db="pubmed",
        term=literature_filter.apply_query(query) if literature_filter else query,
        retmode="json",
        retmax=retmax,
        sort="relevance",
        **date_params,
    )
    return payload.get("esearchresult", {}).get("idlist", [])


def pubmed_query_attempts(dataset: str, feature_terms: list[str], outcome_terms: list[str], outcome_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    feature_clause = _pubmed_or_clause(feature_terms, limit=8)
    if not feature_clause:
        return []
    endpoint_clause = _pubmed_or_clause(endpoint_query_terms(dataset, outcome_cfg), limit=10)
    strict_outcome_clause = _pubmed_or_clause(outcome_terms, limit=8)
    disease_clause = _pubmed_or_clause(disease_query_terms(dataset, outcome_cfg), limit=5)
    attempts: list[dict[str, Any]] = []
    if strict_outcome_clause:
        attempts.append({"strategy": "feature_and_endpoint_aliases", "query": f"({feature_clause}) AND ({strict_outcome_clause})"})
    if endpoint_clause:
        attempts.append({"strategy": "feature_and_broad_endpoint_terms", "query": f"({feature_clause}) AND ({endpoint_clause})"})
    if disease_clause:
        attempts.append({"strategy": "feature_and_disease_terms", "query": f"({feature_clause}) AND ({disease_clause})"})
    attempts.append({"strategy": "feature_only_for_llm_endpoint_screening", "query": f"({feature_clause})"})
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for attempt in attempts:
        query = str(attempt["query"])
        if query and query not in seen:
            seen.add(query)
            deduped.append(attempt)
    return deduped


def pubmed_search_detailed(dataset: str, feature_terms: list[str], outcome_terms: list[str], outcome_cfg: dict[str, Any], retmax: int = 50, literature_filter: LiteratureFilter | None = None) -> tuple[str, list[str], list[dict[str, Any]]]:
    attempts = pubmed_query_attempts(dataset, feature_terms, outcome_terms, outcome_cfg)
    enriched_attempts: list[dict[str, Any]] = []
    for attempt in attempts:
        query = str(attempt["query"])
        pmids = _pubmed_query(query, retmax=retmax, literature_filter=literature_filter)
        enriched = dict(attempt)
        enriched["query"] = literature_filter.apply_query(query) if literature_filter else query
        if literature_filter:
            enriched["date_params"] = literature_filter.esearch_date_params()
        enriched["n_pmids"] = len(pmids)
        enriched_attempts.append(enriched)
        if pmids:
            return str(enriched["query"]), pmids, enriched_attempts
    last_query = str(attempts[-1]["query"]) if attempts else ""
    return (literature_filter.apply_query(last_query) if literature_filter and last_query else last_query), [], enriched_attempts


def pubmed_search(feature_terms: list[str], outcome_terms: list[str], retmax: int = 50) -> tuple[str, list[str]]:
    outcome_cfg = {"name": "survival", "aliases": outcome_terms}
    query, pmids, _attempts = pubmed_search_detailed("GENERIC", feature_terms, outcome_terms, outcome_cfg, retmax=retmax)
    return query, pmids


def _legacy_empty_pubtator_block() -> dict[str, Any]:
    return {
        "skipped": True,
        "reason": "PubMed abstract retrieval is the primary evidence source.",
        "relation_type": "ANY",
        "direct_relations": [],
        "relation_query": None,
        "relation_search_results": [],
    }


def _pubmed_abstract_block(query: str | None, pmids: list[str], articles: list[dict[str, str]], attempts: list[dict[str, Any]], filter_rejections: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "used": True,
        "query": query,
        "pmids": pmids,
        "articles": articles,
        "query_attempts": attempts,
        "filter_rejections": filter_rejections or {},
    }


def _old_pubmed_search_unused(feature_terms: list[str], outcome_terms: list[str], retmax: int = 20) -> tuple[str, list[str]]:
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
        records.append({"pmid": pmid, "title": title, "abstract": "\n".join(abstract_parts),
                        **publication_date(article)})
    return records


def _filter_articles(articles: list[dict[str, str]], literature_filter: LiteratureFilter | None) -> tuple[list[dict[str, str]], dict[str, int]]:
    if literature_filter is None:
        return articles, {}
    retained: list[dict[str, str]] = []
    rejected: dict[str, int] = {}
    for article in articles:
        reason = literature_filter.rejection_reason(article)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            retained.append(article)
    return retained, rejected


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


def pubmed_fetch_abstracts_batched(pmids: list[str], batch_size: int = FAST_PUBMED_EFETCH_BATCH_SIZE) -> list[dict[str, str]]:
    if not pmids:
        return []
    records: list[dict[str, str]] = []
    for start in range(0, len(pmids), max(1, int(batch_size))):
        batch = pmids[start : start + max(1, int(batch_size))]
        records.extend(_pubmed_fetch_batch(batch))
    return records


def _normalize_match_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _matchable_terms(terms: list[str], *, limit: int = 8) -> list[str]:
    out: list[str] = []
    for term in dedupe_terms(terms)[:limit]:
        normalized = _normalize_match_text(term)
        if len(normalized) < 3:
            continue
        out.append(normalized)
    return out


def _article_text(article: dict[str, str]) -> str:
    return _normalize_match_text(f"{article.get('title', '')} {article.get('abstract', '')}")


def _batch_feature_query(dataset: str, feature_terms_by_key: dict[str, list[str]], outcome_cfg: dict[str, Any], *, include_endpoint: bool) -> str:
    feature_clauses = []
    for terms in feature_terms_by_key.values():
        clause = _pubmed_or_clause(terms, limit=3)
        if clause:
            feature_clauses.append(f"({clause})")
    if not feature_clauses:
        return ""
    feature_query = " OR ".join(feature_clauses)
    if not include_endpoint:
        return f"({feature_query})"
    endpoint_clause = _pubmed_or_clause(endpoint_query_terms(dataset, outcome_cfg), limit=8)
    if not endpoint_clause:
        return f"({feature_query})"
    return f"({feature_query}) AND ({endpoint_clause})"


def _assign_batch_articles_to_features(
    *,
    articles: list[dict[str, str]],
    pmids: list[str],
    feature_terms_by_key: dict[str, list[str]],
    query: str,
    strategy: str,
    per_feature_limit: int,
) -> dict[str, dict[str, Any]]:
    article_by_pmid = {str(article.get("pmid", "")): article for article in articles if article.get("pmid")}
    article_text_by_pmid = {pmid: _article_text(article) for pmid, article in article_by_pmid.items()}
    assigned: dict[str, dict[str, Any]] = {}
    for feature_key, terms in feature_terms_by_key.items():
        match_terms = _matchable_terms(terms)
        feature_pmids: list[str] = []
        feature_articles: list[dict[str, str]] = []
        for pmid in pmids:
            article = article_by_pmid.get(str(pmid))
            if not article:
                continue
            text = article_text_by_pmid.get(str(pmid), "")
            if match_terms and not any(term in text for term in match_terms):
                continue
            feature_pmids.append(str(pmid))
            feature_articles.append(article)
            if len(feature_articles) >= per_feature_limit:
                break
        assigned[feature_key] = _pubmed_abstract_block(
            query,
            feature_pmids,
            feature_articles,
            [{"strategy": strategy, "query": query, "n_pmids": len(pmids), "fast_batch": True}],
        )
    return assigned


def fast_pubmed_blocks_for_features(
    dataset: str,
    cfg: dict[str, Any],
    feature_keys: list[str],
    *,
    pubmed_retmax: int,
    batch_size: int,
    batch_retmax: int,
    checkpoint_dir: Path | None = None,
    literature_filter: LiteratureFilter | None = None,
) -> dict[str, dict[str, Any]]:
    outcome_cfg = cfg["outcome"]
    blocks: dict[str, dict[str, Any]] = {}
    for start in tqdm(range(0, len(feature_keys), max(1, int(batch_size))), desc=f"Fast PubMed [{dataset}]", unit="batch"):
        keys = feature_keys[start : start + max(1, int(batch_size))]
        feature_terms_by_key = {feature_key: entity_query_terms(cfg["features"][feature_key]) for feature_key in keys}
        part_path = None
        if checkpoint_dir is not None:
            fingerprint = hashlib.sha256(json.dumps({
                "dataset": dataset,
                "terms": feature_terms_by_key,
                "outcome": outcome_cfg,
                "pubmed_retmax": pubmed_retmax,
                "batch_retmax": batch_retmax,
                "literature_filter": literature_filter.to_dict() if literature_filter else None,
            }, sort_keys=True, default=str).encode()).hexdigest()[:16]
            part_path = checkpoint_dir / f"{start:06d}_{fingerprint}.json"
            if part_path.exists():
                cached = json.loads(part_path.read_text())
                if set(cached) == set(keys):
                    blocks.update(cached)
                    continue
        pmids_seen: set[str] = set()
        ordered_pmids_seen: list[str] = []
        articles_by_pmid: dict[str, dict[str, str]] = {}
        query_attempts: list[dict[str, Any]] = []
        selected_query = ""
        for include_endpoint, strategy in (
            (True, "batched_features_and_endpoint_terms"),
            (False, "batched_features_only_for_llm_endpoint_screening"),
        ):
            query = _batch_feature_query(dataset, feature_terms_by_key, outcome_cfg, include_endpoint=include_endpoint)
            if not query:
                continue
            filtered_query = literature_filter.apply_query(query) if literature_filter else query
            selected_query = selected_query or filtered_query
            pmids = _pubmed_query(query, retmax=max(pubmed_retmax, batch_retmax), literature_filter=literature_filter)
            query_attempts.append({"strategy": strategy, "query": filtered_query, "n_pmids": len(pmids), "fast_batch": True,
                                   "date_params": literature_filter.esearch_date_params() if literature_filter else {}})
            new_pmids = [str(pmid) for pmid in pmids if str(pmid) not in pmids_seen]
            for pmid in new_pmids:
                pmids_seen.add(pmid)
                ordered_pmids_seen.append(pmid)
            fetched, rejected = _filter_articles(pubmed_fetch_abstracts_batched(new_pmids), literature_filter)
            query_attempts[-1]["filter_rejections"] = rejected
            for article in fetched:
                if article.get("pmid"):
                    articles_by_pmid[str(article["pmid"])] = article

        ordered_pmids = [pmid for pmid in ordered_pmids_seen if pmid in articles_by_pmid]
        assigned = _assign_batch_articles_to_features(
            articles=list(articles_by_pmid.values()),
            pmids=ordered_pmids,
            feature_terms_by_key=feature_terms_by_key,
            query=selected_query,
            strategy="fast_batched_pubmed_assignment",
            per_feature_limit=pubmed_retmax,
        )
        for feature_key in keys:
            block = assigned.get(feature_key) or _pubmed_abstract_block(selected_query, [], [], query_attempts)
            block["query_attempts"] = query_attempts
            blocks[feature_key] = block
        if part_path is not None:
            part_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = part_path.with_name(part_path.name + ".tmp")
            temp_path.write_text(json.dumps({key: blocks[key] for key in keys}, ensure_ascii=False))
            os.replace(temp_path, part_path)
    return blocks


def build_feature_bundle(
    dataset: str,
    cfg: dict[str, Any],
    feature_key: str,
    autocomplete_limit: int = 10,
    pubmed_retmax: int = 50,
    pubmed_block: dict[str, Any] | None = None,
    literature_filter: LiteratureFilter | None = None,
) -> dict[str, Any]:
    feature_cfg = cfg["features"][feature_key]
    outcome_cfg = cfg["outcome"]
    feature_terms = entity_query_terms(feature_cfg)
    outcome_terms = endpoint_query_terms(dataset, outcome_cfg)
    selected_feature = synthetic_candidate(feature_cfg, feature_terms[0] if feature_terms else feature_key)
    selected_feature_query = feature_terms[0] if feature_terms else feature_key
    if pubmed_block is None:
        fallback_query, fallback_pmids, query_attempts = pubmed_search_detailed(
            dataset,
            feature_terms,
            outcome_terms,
            outcome_cfg,
            retmax=pubmed_retmax,
            literature_filter=literature_filter,
        )
        fallback_articles = pubmed_fetch_abstracts(fallback_pmids)
        fallback_articles, rejected = _filter_articles(fallback_articles, literature_filter)
        retained_pmids = [str(article["pmid"]) for article in fallback_articles if article.get("pmid")]
        pubmed_block = _pubmed_abstract_block(fallback_query, retained_pmids, fallback_articles, query_attempts, rejected)

    return {
        "feature": {
            "key": feature_key,
            "query": feature_cfg["name"],
            "concept": feature_cfg.get("concept"),
            "definition": feature_cfg.get("definition"),
            "aliases": list(feature_cfg.get("aliases", [])),
            "query_terms": feature_terms,
            "selected": selected_feature,
            "candidates": [selected_feature],
            "relation_token": None,
            "selected_query": selected_feature_query,
        },
        "pubtator3": _legacy_empty_pubtator_block(),
        "pubmed_abstracts": pubmed_block,
        "pubmed_fallback": pubmed_block,
    }

def build_stage1_bundle(
    dataset: str = "ADNI",
    autocomplete_limit: int = 10,
    pubmed_retmax: int = 50,
    csv_path: str | os.PathLike[str] | None = None,
    fast_pubmed: bool = False,
    pubmed_batch_size: int = 12,
    pubmed_batch_retmax: int = 250,
    checkpoint_dir: Path | None = None,
    literature_filter: LiteratureFilter | None = None,
) -> dict[str, Any]:
    dataset = str(dataset).upper()
    cfg = stage1_dataset(dataset, csv_path)
    outcome_cfg = cfg["outcome"]
    outcome_terms = endpoint_query_terms(dataset, outcome_cfg)
    selected_outcome = synthetic_candidate(outcome_cfg, outcome_terms[0] if outcome_terms else outcome_cfg.get("name"))
    selected_outcome_query = outcome_terms[0] if outcome_terms else outcome_cfg.get("name")

    features = {}
    selected_keys = list(cfg["features"])
    fast_pubmed_blocks: dict[str, dict[str, Any]] = {}
    if fast_pubmed:
        fast_pubmed_blocks = fast_pubmed_blocks_for_features(
            dataset,
            cfg,
            selected_keys,
            pubmed_retmax=pubmed_retmax,
            batch_size=pubmed_batch_size,
            batch_retmax=pubmed_batch_retmax,
            checkpoint_dir=checkpoint_dir,
            literature_filter=literature_filter,
        )
    for feature_key in tqdm(selected_keys, desc=f"Stage 1 [{dataset}]", unit="feature"):
        features[feature_key] = build_feature_bundle(
            dataset,
            cfg,
            feature_key,
            autocomplete_limit,
            pubmed_retmax,
            pubmed_block=fast_pubmed_blocks.get(feature_key),
            literature_filter=literature_filter,
        )

    return {
        "dataset": dataset,
        "data_path": str(Path(csv_path).resolve()) if csv_path else None,
        "retrieval_mode": "fast_batched_pubmed" if fast_pubmed else "per_feature_pubmed",
        "retrieval_config": {"pubmed_retmax": pubmed_retmax, "fast_pubmed": fast_pubmed,
                             "pubmed_batch_size": pubmed_batch_size, "pubmed_batch_retmax": pubmed_batch_retmax},
        "literature_filter": literature_filter.to_dict() if literature_filter else None,
        "feature_keys": selected_keys,
        "outcome": {
            "query": outcome_cfg["name"],
            "concept": outcome_cfg.get("concept"),
            "definition": outcome_cfg.get("definition"),
            "aliases": list(outcome_cfg.get("aliases", [])),
            "query_terms": outcome_terms,
            "selected": selected_outcome,
            "candidates": [selected_outcome],
            "relation_token": None,
            "selected_query": selected_outcome_query,
        },
        "features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 PubMed abstract retrieval.")
    parser.add_argument("--dataset", default="ADNI", choices=dataset_names())
    parser.add_argument("--autocomplete-limit", type=int, default=10)
    parser.add_argument("--pubmed-retmax", type=int, default=50)
    parser.add_argument("--fast-pubmed", action="store_true")
    parser.add_argument("--pubmed-batch-size", type=int, default=12)
    parser.add_argument("--pubmed-batch-retmax", type=int, default=250)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--exclude-cohort-mentions", action="store_true")
    parser.add_argument("--cohort-term", action="append", default=None, help="Cohort phrase to exclude; repeatable")
    parser.add_argument("--published-from", default=None, help="Inclusive ISO publication date")
    parser.add_argument("--published-until", default=None, help="Inclusive ISO publication date")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    literature_filter = LiteratureFilter.for_dataset(
        args.dataset, exclude_cohort_mentions=args.exclude_cohort_mentions,
        cohort_terms=args.cohort_term, published_from=args.published_from,
        published_until=args.published_until,
    ) if args.exclude_cohort_mentions or args.published_from or args.published_until else None

    payload = build_stage1_bundle(
        dataset=args.dataset,
        autocomplete_limit=args.autocomplete_limit,
        pubmed_retmax=args.pubmed_retmax,
        csv_path=args.data_path,
        fast_pubmed=args.fast_pubmed,
        pubmed_batch_size=args.pubmed_batch_size,
        pubmed_batch_retmax=args.pubmed_batch_retmax,
        literature_filter=literature_filter,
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
