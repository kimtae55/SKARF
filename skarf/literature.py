"""Public literature pipeline: PubMed retrieval, LLM verification, and scores.

The returned object keeps paths to every intermediate artifact and exposes
``score()`` so a reader can follow ``build(...).score()`` in the manuscript.
No Neo4j service is needed for the manuscript knowledge-score formula.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skarf.filters import LiteratureFilter
from skarf.knowledge_scores import KnowledgeScores, score_verified_evidence
from skarf.pubmed import build_stage1_bundle
from skarf.llm_verification import build_stage2_bundle


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class KnowledgeResult:
    """Verified source-linked evidence and feature-level literature scores."""

    dataset: str
    scores: dict[str, float]
    raw_scores: dict[str, float]
    support_counts: dict[str, int]
    contradiction_counts: dict[str, int]
    output_dir: Path
    retrieval_path: Path
    verification_path: Path
    scores_path: Path

    def score(self) -> dict[str, float]:
        """Return max-normalized manuscript knowledge scores by feature name."""
        return dict(self.scores)


def build_knowledge(
    dataset: str,
    *,
    provider: str,
    model: str,
    reasoning_effort: str | None = None,
    csv_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    exclude_cohort_mentions: bool = False,
    cohort_terms: list[str] | tuple[str, ...] | None = None,
    published_from: str | None = None,
    published_until: str | None = None,
    pubmed_retmax: int = 50,
    fast_pubmed: bool = False,
    pubmed_batch_size: int = 12,
    pubmed_batch_retmax: int = 250,
    max_articles: int = 50,
    force_retrieval: bool = False,
    force_verification: bool = False,
) -> KnowledgeResult:
    """Build an auditable prior without requiring Neo4j.

    Publication dates are inclusive. Cohort filtering removes articles whose
    title or abstract explicitly names the selected cohort. Each feature's
    first ``max_articles`` retrieved abstracts are sent to the verifier.
    Existing paid responses are resumed only when their inputs and model match.
    """
    dataset = str(dataset).upper()
    if pubmed_retmax < 1 or max_articles < 1:
        raise ValueError("pubmed_retmax and max_articles must be positive")
    literature_filter = LiteratureFilter.for_dataset(
        dataset, exclude_cohort_mentions=exclude_cohort_mentions,
        cohort_terms=cohort_terms, published_from=published_from,
        published_until=published_until,
    ) if exclude_cohort_mentions or published_from or published_until else None
    config = {
        "dataset": dataset, "provider": provider, "model": model,
        "reasoning_effort": reasoning_effort,
        "csv_path": str(Path(csv_path).resolve()) if csv_path else None,
        "literature_filter": literature_filter.to_dict() if literature_filter else None,
        "retrieval_config": {"pubmed_retmax": pubmed_retmax, "fast_pubmed": fast_pubmed,
                             "pubmed_batch_size": pubmed_batch_size, "pubmed_batch_retmax": pubmed_batch_retmax},
        "max_articles": max_articles,
    }
    slug = re.sub(r"[^a-z0-9]+", "_", f"{provider}_{model}".lower()).strip("_")
    root = Path(output_dir) if output_dir else Path("results/skarf_knowledge") / dataset.lower() / f"{slug}_{_digest(config)[:12]}"
    config_path = root / "config.json"
    retrieval_path = root / "retrieval.json"
    verification_path = root / "verification.json"
    scores_path = root / "knowledge_scores.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Output directory has another configuration: {root}")
    _write_json(config_path, config)

    if retrieval_path.exists() and not force_retrieval:
        stage1 = json.loads(retrieval_path.read_text())
        if (stage1.get("dataset") != dataset or
                stage1.get("literature_filter") != config["literature_filter"] or
                stage1.get("retrieval_config") != config["retrieval_config"] or
                stage1.get("data_path") != config["csv_path"]):
            raise ValueError("Cached retrieval does not match this configuration")
    else:
        stage1 = build_stage1_bundle(
            dataset=dataset, pubmed_retmax=pubmed_retmax, csv_path=csv_path,
            fast_pubmed=fast_pubmed, pubmed_batch_size=pubmed_batch_size,
            pubmed_batch_retmax=pubmed_batch_retmax, literature_filter=literature_filter,
            checkpoint_dir=root / "retrieval_parts" if fast_pubmed else None,
        )
        _write_json(retrieval_path, stage1)

    stage1_sha256 = _digest(stage1)
    existing = json.loads(verification_path.read_text()) if verification_path.exists() and not (force_verification or force_retrieval) else None
    if existing is not None and (existing.get("stage1_sha256") != stage1_sha256 or
                                 existing.get("provider") != provider or
                                 existing.get("model") != model or
                                 existing.get("reasoning_effort") != reasoning_effort or
                                 existing.get("max_articles") != max_articles):
        raise ValueError("Cached verification does not match retrieval, model, or max_articles")
    if existing is not None and set(existing.get("features", {})) == set(stage1["features"]):
        stage2 = existing
    else:
        stage2 = build_stage2_bundle(
            stage1, provider, model, retrieval_path, existing_payload=existing,
            checkpoint_path=verification_path, max_articles=max_articles,
            reasoning_effort=reasoning_effort,
        )
        _write_json(verification_path, stage2)

    scored: KnowledgeScores = score_verified_evidence(stage2)
    _write_json(scores_path, {"dataset": dataset, "provider": provider, "model": model,
                              "reasoning_effort": reasoning_effort,
                              "stage1_sha256": stage1_sha256,
                              "stage2_sha256": _digest(stage2),
                              "literature_filter": config["literature_filter"],
                              **scored.to_dict()})
    return KnowledgeResult(dataset, scored.scores, scored.raw_scores, scored.support_counts,
                           scored.contradiction_counts, root, retrieval_path,
                           verification_path, scores_path)


# Keep the complete, inspectable signature of build_knowledge in the short
# paper-facing name. Both names construct exactly the same cached evidence.
build = build_knowledge
