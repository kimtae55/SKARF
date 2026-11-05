"""SKARF: source-linked literature evidence and survival forests.

``build`` retrieves and verifies PubMed evidence; ``fit_random_survival_forest``
and ``fit_knowledge_random_survival_forest`` provide the paper-facing model
API. All implementation modules live in this one package.
"""

from skarf.filters import LiteratureFilter
from skarf.forest import (
    DEFAULT_LAMBDA_GRID,
    RSFModel,
    SKARF,
    fit_knowledge_random_survival_forest,
    fit_random_survival_forest,
)
from skarf.knowledge_scores import KnowledgeScores, score_verified_evidence
from skarf.literature import KnowledgeResult, build, build_knowledge

__all__ = [
    "build", "build_knowledge", "KnowledgeResult", "LiteratureFilter",
    "KnowledgeScores", "score_verified_evidence", "SKARF", "RSFModel",
    "DEFAULT_LAMBDA_GRID", "fit_random_survival_forest",
    "fit_knowledge_random_survival_forest",
]
