"""Manuscript knowledge scores from verifier-retained PubMed claims."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class KnowledgeScores:
    scores: dict[str, float]
    raw_scores: dict[str, float]
    support_counts: dict[str, int]
    contradiction_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_verified_evidence(stage2: dict[str, Any], *, epsilon: float = 1e-12) -> KnowledgeScores:
    """Compute ``log(1+n+) * (1-n-/(n++n-+1))``, then max-normalize.

    Only retained support and contradiction records contribute. An unclear or
    rejected record never counts as contradictory evidence. The score does not
    use Stage 3's optional graph-path smoothing or its conflict exclusion flag.
    """
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    features = stage2.get("features")
    if not isinstance(features, dict):
        raise ValueError("stage2 must contain a features mapping")
    support: dict[str, int] = {}
    contradiction: dict[str, int] = {}
    raw: dict[str, float] = {}
    for name, feature in features.items():
        records = feature.get("paper_records", [])
        if not isinstance(records, list):
            raise ValueError(f"paper_records for {name} must be a list")
        seen: set[str] = set()
        plus = minus = 0
        for record in records:
            if not isinstance(record, dict) or not record.get("keep", False):
                continue
            pmid = str(record.get("pmid", ""))
            if not pmid or pmid in seen:
                continue
            seen.add(pmid)
            polarity = record.get("polarity")
            plus += polarity == "support"
            minus += polarity == "contradict"
        support[str(name)] = int(plus)
        contradiction[str(name)] = int(minus)
        raw[str(name)] = math.log1p(plus) * (1.0 - minus / (plus + minus + 1.0))
    maximum = max(raw.values(), default=0.0)
    scores = {name: (value / (maximum + epsilon) if maximum > 0 else 0.0)
              for name, value in raw.items()}
    return KnowledgeScores(scores, raw, support, contradiction)
