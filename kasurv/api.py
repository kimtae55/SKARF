from __future__ import annotations

import json
import os
from pathlib import Path

from kasurv.stage1 import OUTDIR as STAGE1_OUTDIR
from kasurv.stage1 import build_stage1_bundle
from kasurv.stage2 import OUTDIR as STAGE2_OUTDIR
from kasurv.stage2 import build_stage2_bundle, load_stage1
from kasurv.stage3 import DEFAULT_DATABASE, KnowledgeGraph, Neo4jConfig


def _default_stage1_out(dataset: str) -> Path:
    return STAGE1_OUTDIR / f"{dataset.lower()}_stage1.json"


def _default_stage2_out(dataset: str, provider: str) -> Path:
    return STAGE2_OUTDIR / f"{dataset.lower()}_stage2_{provider}.json"


def build(
    dataset: str,
    provider: str,
    model: str,
    *,
    autocomplete_limit: int = 10,
    pubmed_retmax: int = 50,
    csv_path: str | os.PathLike[str] | None = None,
    stage1_out: str | os.PathLike[str] | None = None,
    stage2_out: str | os.PathLike[str] | None = None,
    neo4j_uri: str | None = None,
    neo4j_username: str | None = None,
    neo4j_password: str | None = None,
    neo4j_database: str = DEFAULT_DATABASE,
    replace_dataset: bool = True,
    force_stage1: bool = False,
    force_stage2: bool = False,
    fast_pubmed: bool = False,
    pubmed_batch_size: int = 12,
    pubmed_batch_retmax: int = 250,
) -> KnowledgeGraph:
    stage1_path = Path(stage1_out) if stage1_out else _default_stage1_out(dataset)
    stage2_path = Path(stage2_out) if stage2_out else _default_stage2_out(dataset, provider)

    if stage1_path.exists() and not force_stage1:
        stage1_payload = load_stage1(stage1_path)
    else:
        stage1_payload = build_stage1_bundle(
            dataset=dataset,
            autocomplete_limit=autocomplete_limit,
            pubmed_retmax=pubmed_retmax,
            csv_path=csv_path,
            fast_pubmed=fast_pubmed,
            pubmed_batch_size=pubmed_batch_size,
            pubmed_batch_retmax=pubmed_batch_retmax,
        )
        stage1_path.parent.mkdir(parents=True, exist_ok=True)
        stage1_path.write_text(json.dumps(stage1_payload, indent=2, ensure_ascii=False))

    if stage2_path.exists() and not force_stage2:
        stage2_payload = json.loads(stage2_path.read_text())
    else:
        if stage2_path.exists():
            stage2_path.unlink()
        stage2_payload = build_stage2_bundle(
            stage1_payload,
            provider,
            model,
            stage1_path,
            existing_payload=None,
            checkpoint_path=stage2_path,
        )
        stage2_path.parent.mkdir(parents=True, exist_ok=True)
        stage2_path.write_text(json.dumps(stage2_payload, indent=2, ensure_ascii=False))

    config = Neo4jConfig(
        uri=neo4j_uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        username=neo4j_username or os.environ.get("NEO4J_USERNAME", "neo4j"),
        password=neo4j_password or os.environ.get("NEO4J_PASSWORD", "neo4j"),
        database=neo4j_database or os.environ.get("NEO4J_DATABASE", DEFAULT_DATABASE),
    )
    kg = KnowledgeGraph(stage2_payload, config)
    kg.build(replace_dataset=replace_dataset)
    return kg
