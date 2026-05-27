"""Stage 3: build a Neo4j knowledge graph from Stage 2 results.

This module turns the deterministic Stage 2 output into a Neo4j graph.
It is written as a reusable class so it can later back the package API:

    kg = KnowledgeGraph.from_stage2(...)
    kg.build()
    cox_w, rsf_w = kg.score(group=False)
    cox_w, rsf_w = kg.score(group=True)

Current responsibility:
- create Neo4j nodes and relationships from Stage 2 output;
- persist both an evidence graph (Feature/Concept/Outcome/Paper/Claim) and a
  collapsed scoring graph;
- export visualizable graph artifacts; and
- compute deterministic feature-level and group-level scores.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None

try:
    from sklearn.cluster import SpectralClustering
    from sklearn.metrics import normalized_mutual_info_score
except ImportError:  # pragma: no cover
    SpectralClustering = None
    normalized_mutual_info_score = None

STAGE2_DEFAULT = Path("results/stage2/adni_stage2_openai.json")
DEFAULT_DATABASE = "neo4j"

try:
    from neo4j import GraphDatabase
except ImportError:  # pragma: no cover
    GraphDatabase = None


@dataclass
class Neo4jConfig:
    uri: str
    username: str
    password: str
    database: str = DEFAULT_DATABASE


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


class KnowledgeGraph:
    """Neo4j-backed knowledge graph built from Stage 2 results."""

    def __init__(self, stage2_payload: dict[str, Any], config: Neo4jConfig):
        if GraphDatabase is None:
            raise ImportError("neo4j package is required. Install it with: pip install neo4j")
        self.payload = stage2_payload
        self.dataset = stage2_payload["dataset"]
        self.config = config
        self.last_score_info: dict[str, Any] | None = None
        self.driver = GraphDatabase.driver(
            config.uri,
            auth=(config.username, config.password),
        )

    @classmethod
    def from_stage2_file(
        cls,
        stage2_path: Path,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str = DEFAULT_DATABASE,
    ) -> "KnowledgeGraph":
        payload = json.loads(stage2_path.read_text())
        config = Neo4jConfig(
            uri=uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            username=username or os.environ.get("NEO4J_USERNAME", "neo4j"),
            password=password or os.environ.get("NEO4J_PASSWORD", "neo4j"),
            database=database or os.environ.get("NEO4J_DATABASE", DEFAULT_DATABASE),
        )
        return cls(payload, config)

    def close(self) -> None:
        self.driver.close()

    def __enter__(self) -> "KnowledgeGraph":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def dataset_node_id(self) -> str:
        return f"dataset:{self.dataset}"

    def outcome_node_id(self) -> str:
        outcome_name = self.payload["outcome"]["name"]
        return f"dataset:{self.dataset}:outcome:{slugify(outcome_name)}"

    def feature_node_id(self, feature_key: str) -> str:
        return f"dataset:{self.dataset}:feature:{slugify(feature_key)}"

    def concept_node_id(self, concept_name: str, concept_type: str) -> str:
        return f"dataset:{self.dataset}:concept:{slugify(concept_type)}:{slugify(concept_name)}"

    @staticmethod
    def paper_node_id(pmid: str) -> str:
        return f"paper:{slugify(pmid) if pmid else 'unknown'}"

    @staticmethod
    def edge_weight(n_supporting: int, n_contradicting: int) -> float:
        return n_supporting / (n_supporting + n_contradicting + 1)

    def clear_dataset(self) -> None:
        query = "MATCH (n {dataset: $dataset}) DETACH DELETE n"
        with self.driver.session(database=self.config.database) as session:
            session.run(query, dataset=self.dataset)

    def ensure_constraints(self) -> None:
        queries = [
            "CREATE CONSTRAINT dataset_id IF NOT EXISTS FOR (n:Dataset) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT feature_id IF NOT EXISTS FOR (n:Feature) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (n:Concept) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT outcome_id IF NOT EXISTS FOR (n:Outcome) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (n:Paper) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (n:Claim) REQUIRE n.id IS UNIQUE",
        ]
        with self.driver.session(database=self.config.database) as session:
            for query in queries:
                session.run(query)

    def build(self, replace_dataset: bool = False) -> None:
        self.ensure_constraints()
        if replace_dataset:
            self.clear_dataset()
        with self.driver.session(database=self.config.database) as session:
            self._merge_dataset(session)
            self._merge_outcome(session)
            for feature_key, feature_record in self.payload["features"].items():
                self._ingest_feature(session, feature_key, feature_record)

    def _merge_dataset(self, session) -> None:
        session.run(
            """
            MERGE (d:Dataset {id: $id})
            SET d.name = $name,
                d.dataset = $dataset,
                d.stage1_source = $stage1_source,
                d.provider = $provider,
                d.model = $model
            """,
            id=self.dataset_node_id(),
            name=self.dataset,
            dataset=self.dataset,
            stage1_source=self.payload.get("stage1_source"),
            provider=self.payload.get("provider"),
            model=self.payload.get("model"),
        )

    def _merge_outcome(self, session) -> None:
        outcome = self.payload["outcome"]
        session.run(
            """
            MATCH (d:Dataset {id: $dataset_id})
            MERGE (o:Outcome {id: $id})
            SET o.dataset = $dataset,
                o.name = $name,
                o.definition = $definition,
                o.concept_type = $concept_type,
                o.selected_entity = $selected_entity
            MERGE (d)-[:HAS_OUTCOME]->(o)
            """,
            dataset_id=self.dataset_node_id(),
            id=self.outcome_node_id(),
            dataset=self.dataset,
            name=outcome["name"],
            definition=outcome.get("definition"),
            concept_type=outcome.get("concept_type"),
            selected_entity=json.dumps(outcome.get("selected"), ensure_ascii=False),
        )

    def _ingest_feature(self, session, feature_key: str, feature_record: dict[str, Any]) -> None:
        aggregate = feature_record["aggregate"]
        canonical_feature = aggregate["canonical_feature_concept"]
        canonical_outcome = aggregate["canonical_outcome_concept"]

        feature_id = self.feature_node_id(feature_key)
        feature_concept_id = canonical_feature.get("id") or self.concept_node_id(canonical_feature["name"], canonical_feature["type"])
        outcome_concept_id = canonical_outcome.get("id") or self.concept_node_id(canonical_outcome["name"], canonical_outcome["type"])

        session.run(
            """
            MATCH (d:Dataset {id: $dataset_id})
            MERGE (f:Feature {id: $feature_id})
            SET f.dataset = $dataset,
                f.key = $feature_key,
                f.feature_included = $feature_included,
                f.exclusion_reason = $exclusion_reason,
                f.n_supporting_papers = $n_supporting_papers,
                f.n_contradicting_papers = $n_contradicting_papers,
                f.n_unclear_papers = $n_unclear_papers,
                f.n_kept_papers = $n_kept_papers,
                f.route = $route,
                f.feature_match_decision = $feature_match_decision,
                f.feature_match_reason = $feature_match_reason
            MERGE (d)-[:HAS_FEATURE]->(f)
            """,
            dataset_id=self.dataset_node_id(),
            feature_id=feature_id,
            dataset=self.dataset,
            feature_key=feature_key,
            feature_included=aggregate["feature_included"],
            exclusion_reason=aggregate["exclusion_reason"],
            n_supporting_papers=aggregate["n_supporting_papers"],
            n_contradicting_papers=aggregate["n_contradicting_papers"],
            n_unclear_papers=aggregate["n_unclear_papers"],
            n_kept_papers=aggregate["n_kept_papers"],
            route=feature_record["route"],
            feature_match_decision=feature_record["feature_match_decision"],
            feature_match_reason=feature_record["feature_match_reason"],
        )

        for concept in aggregate.get("concepts", []):
            self._merge_concept(session, concept)
        if not aggregate.get("concepts"):
            self._merge_concept(session, canonical_feature)
            self._merge_concept(session, canonical_outcome)

        session.run(
            """
            MATCH (f:Feature {id: $feature_id})
            MATCH (c:Concept {id: $concept_id})
            MERGE (f)-[:REFERS_TO_CONCEPT {dataset: $dataset}]->(c)
            """,
            feature_id=feature_id,
            concept_id=feature_concept_id,
            dataset=self.dataset,
        )

        session.run(
            """
            MATCH (c:Concept {id: $concept_id})
            MATCH (o:Outcome {id: $outcome_id})
            MERGE (c)-[:REFERS_TO_OUTCOME {dataset: $dataset}]->(o)
            """,
            concept_id=outcome_concept_id,
            outcome_id=self.outcome_node_id(),
            dataset=self.dataset,
        )

        for claim in aggregate.get("claims", []):
            self._merge_claim(session, claim)

        for edge in aggregate["edge_statistics"]:
            self._merge_edge(session, feature_key, edge, feature_concept_id, outcome_concept_id)

    def _merge_concept(self, session, concept: dict[str, Any]) -> None:
        session.run(
            """
            MERGE (c:Concept {id: $id})
            SET c.dataset = $dataset,
                c.name = $name,
                c.concept_type = $concept_type,
                c.source = $source,
                c.aliases = $aliases,
                c.surface_form = $surface_form,
                c.surface_type = $surface_type,
                c.resolution = $resolution
            """,
            id=concept.get("id") or self.concept_node_id(concept["name"], concept["type"]),
            dataset=self.dataset,
            name=concept["name"],
            concept_type=concept["type"],
            source=concept.get("source"),
            aliases=json.dumps(concept.get("aliases", []), ensure_ascii=False),
            surface_form=concept.get("surface_form"),
            surface_type=concept.get("surface_type"),
            resolution=concept.get("resolution"),
        )

    def _merge_claim(self, session, claim: dict[str, Any]) -> None:
        polarity_edge = {
            "support": "SUPPORTS",
            "contradict": "CONTRADICTS",
            "unclear": "MENTIONS",
        }.get(claim.get("polarity", "unclear"), "MENTIONS")

        session.run(
            """
            MERGE (p:Paper {id: $paper_id})
            SET p.dataset = $dataset,
                p.pmid = $pmid,
                p.title = $title
            """,
            paper_id=claim["paper_id"],
            dataset=self.dataset,
            pmid=claim.get("pmid"),
            title=claim.get("title"),
        )

        session.run(
            """
            MERGE (q:Claim {id: $claim_id})
            SET q.dataset = $dataset,
                q.relation_type = $relation_type,
                q.polarity = $polarity,
                q.source = $source,
                q.reason = $reason,
                q.feature_key = $feature_key,
                q.feature_to_concept_relation = $feature_to_concept_relation,
                q.population = $population,
                q.endpoint_context = $endpoint_context,
                q.study_design = $study_design
            """,
            claim_id=claim["id"],
            dataset=self.dataset,
            relation_type=claim.get("relation_type"),
            polarity=claim.get("polarity"),
            source=claim.get("source"),
            reason=claim.get("reason"),
            feature_key=claim.get("feature_key"),
            feature_to_concept_relation=claim.get("feature_to_concept_relation"),
            population=claim.get("population"),
            endpoint_context=claim.get("endpoint"),
            study_design=claim.get("study_design"),
        )

        session.run(
            f"""
            MATCH (p:Paper {{id: $paper_id}})
            MATCH (q:Claim {{id: $claim_id}})
            MERGE (p)-[:{polarity_edge} {{dataset: $dataset}}]->(q)
            """,
            paper_id=claim["paper_id"],
            claim_id=claim["id"],
            dataset=self.dataset,
        )

        session.run(
            """
            MATCH (q:Claim {id: $claim_id})
            MATCH (f:Feature {id: $feature_id})
            MERGE (q)-[:ABOUT_FEATURE {dataset: $dataset}]->(f)
            """,
            claim_id=claim["id"],
            feature_id=claim["feature_id"],
            dataset=self.dataset,
        )
        session.run(
            """
            MATCH (q:Claim {id: $claim_id})
            MATCH (c:Concept {id: $concept_id})
            MERGE (q)-[:ABOUT_FEATURE_CONCEPT {dataset: $dataset}]->(c)
            """,
            claim_id=claim["id"],
            concept_id=claim["feature_concept_id"],
            dataset=self.dataset,
        )
        session.run(
            """
            MATCH (q:Claim {id: $claim_id})
            MATCH (c:Concept {id: $concept_id})
            MERGE (q)-[:ABOUT_OUTCOME_CONCEPT {dataset: $dataset}]->(c)
            """,
            claim_id=claim["id"],
            concept_id=claim["outcome_concept_id"],
            dataset=self.dataset,
        )
        session.run(
            """
            MATCH (q:Claim {id: $claim_id})
            MATCH (o:Outcome {id: $outcome_id})
            MERGE (q)-[:ABOUT_OUTCOME {dataset: $dataset}]->(o)
            """,
            claim_id=claim["id"],
            outcome_id=claim["outcome_id"],
            dataset=self.dataset,
        )
        for bridge in claim.get("bridge_concepts", []):
            session.run(
                """
                MATCH (q:Claim {id: $claim_id})
                MATCH (c:Concept {id: $concept_id})
                MERGE (q)-[:ABOUT_BRIDGE_CONCEPT {dataset: $dataset}]->(c)
                """,
                claim_id=claim["id"],
                concept_id=bridge["id"],
                dataset=self.dataset,
            )

    def _merge_edge(self, session, feature_key: str, edge: dict[str, Any], feature_concept_id: str, outcome_concept_id: str) -> None:
        source = edge["source"]
        target = edge["target"]
        relation_type = edge["relation_type"]
        n_support = int(edge.get("n_supporting_papers", 0))
        n_contradict = int(edge.get("n_contradicting_papers", 0))
        n_unclear = int(edge.get("n_unclear_papers", 0))
        weight = self.edge_weight(n_support, n_contradict)

        if source.startswith("dataset:") or source.startswith("paper:"):
            source_id = source
        elif source.startswith("feature:"):
            source_id = self.feature_node_id(feature_key)
        elif source.startswith("concept:"):
            source_id = feature_concept_id
        elif source.startswith("outcome:"):
            source_id = outcome_concept_id
        else:
            raise ValueError(f"Unexpected edge source: {source}")

        if target.startswith("dataset:") or target.startswith("paper:"):
            target_id = target
        elif target.startswith("concept:"):
            target_id = feature_concept_id
        elif target.startswith("outcome:"):
            target_id = outcome_concept_id
        else:
            raise ValueError(f"Unexpected edge target: {target}")

        session.run(
            """
            MATCH (s {id: $source_id})
            MATCH (t {id: $target_id})
            MERGE (s)-[r:RELATES_TO {dataset: $dataset, relation_type: $relation_type}]->(t)
            SET r.weight = $weight,
                r.n_supporting_papers = $n_support,
                r.n_contradicting_papers = $n_contradict,
                r.n_unclear_papers = $n_unclear,
                r.support_pmids = $support_pmids,
                r.contradict_pmids = $contradict_pmids,
                r.unclear_pmids = $unclear_pmids
            """,
            source_id=source_id,
            target_id=target_id,
            dataset=self.dataset,
            relation_type=relation_type,
            weight=weight,
            n_support=n_support,
            n_contradict=n_contradict,
            n_unclear=n_unclear,
            support_pmids=edge.get("support_pmids", []),
            contradict_pmids=edge.get("contradict_pmids", []),
            unclear_pmids=edge.get("unclear_pmids", []),
        )

    def _load_graph(self):
        if nx is None:
            raise ImportError("networkx is required for scoring. Install it with: pip install networkx")

        graph = nx.DiGraph()
        with self.driver.session(database=self.config.database) as session:
            node_rows = session.run(
                """
                MATCH (n {dataset: $dataset})
                WHERE NOT n:Dataset
                RETURN n.id AS id, labels(n) AS labels, properties(n) AS props
                """,
                dataset=self.dataset,
            )
            for row in node_rows:
                props = dict(row["props"])
                labels = list(row["labels"])
                graph.add_node(
                    row["id"],
                    labels=labels,
                    **props,
                )

            edge_rows = session.run(
                """
                MATCH (a {dataset: $dataset})-[r]->(b {dataset: $dataset})
                WHERE NOT a:Dataset AND NOT b:Dataset
                RETURN a.id AS source, b.id AS target, type(r) AS rel_type, properties(r) AS props
                """,
                dataset=self.dataset,
            )
            for row in edge_rows:
                props = dict(row["props"])
                graph.add_edge(
                    row["source"],
                    row["target"],
                    rel_type=row["rel_type"],
                    **props,
                )
        return graph

    def export_graph_json(self, path: Path) -> None:
        graph = self._load_graph()
        payload = {
            "dataset": self.dataset,
            "nodes": [
                {
                    "id": node_id,
                    **{
                        key: value
                        for key, value in attrs.items()
                    },
                }
                for node_id, attrs in graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": source,
                    "target": target,
                    **{
                        key: value
                        for key, value in attrs.items()
                    },
                }
                for source, target, attrs in graph.edges(data=True)
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    def export_graphml(self, path: Path) -> None:
        graph = self._load_graph()
        export_graph = nx.DiGraph()
        for node_id, attrs in graph.nodes(data=True):
            export_graph.add_node(node_id, **self._sanitize_attrs(attrs))
        for source, target, attrs in graph.edges(data=True):
            export_graph.add_edge(source, target, **self._sanitize_attrs(attrs))
        path.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(export_graph, path)

    @staticmethod
    def _sanitize_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
        clean: dict[str, Any] = {}
        for key, value in attrs.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                clean[key] = value
            else:
                clean[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return clean

    def write_visualization_bundle(self, output_dir: Path) -> dict[str, str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "kg_graph.json"
        graphml_path = output_dir / "kg_graph.graphml"
        cypher_path = output_dir / "kg_queries.cypher"
        self.export_graph_json(json_path)
        self.export_graphml(graphml_path)
        cypher_path.write_text(
            "\n".join(
                [
                    "// Evidence graph around claims and papers",
                    "MATCH (p:Paper {dataset: \"" + self.dataset + "\"})-[r]->(q:Claim {dataset: \"" + self.dataset + "\"}) RETURN p, r, q LIMIT 50;",
                    "",
                    "// Feature to concept to outcome scoring paths",
                    "MATCH p=(f:Feature {dataset: \"" + self.dataset + "\"})-[*1..4]->(o:Outcome {dataset: \"" + self.dataset + "\"}) RETURN p LIMIT 50;",
                    "",
                    "// Concept bridge neighborhoods",
                    "MATCH p=(f:Feature {dataset: \"" + self.dataset + "\"})-[:RELATES_TO]->(:Concept)-[:RELATES_TO]->(:Concept)-[:RELATES_TO]->(:Concept) RETURN p LIMIT 50;",
                ]
            )
            + "\n"
        )
        return {
            "json": str(json_path),
            "graphml": str(graphml_path),
            "cypher": str(cypher_path),
        }

    @staticmethod
    def _edge_score(graph, source: str, target: str) -> float:
        edge = graph[source][target]
        return float(edge.get("weight", 1.0))

    def _feature_scores(
        self,
        graph,
        tau: float,
        max_path_length: int,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, int], dict[str, int], dict[str, bool]]:
        outcome_id = self.outcome_node_id()
        raw_scores: dict[str, float] = {}
        support_counts: dict[str, int] = {}
        kept_counts: dict[str, float] = {}
        included_flags: dict[str, bool] = {}

        for node_id, attrs in graph.nodes(data=True):
            if "Feature" not in attrs.get("labels", []):
                continue
            feature_key = attrs["key"]
            feature_included = bool(attrs.get("feature_included", False))
            included_flags[feature_key] = feature_included
            support_counts[feature_key] = int(attrs.get("n_supporting_papers", 0) or 0)
            kept_counts[feature_key] = float(attrs.get("n_kept_papers", 0.0) or 0.0)
            if not feature_included:
                raw_scores[feature_key] = 0.0
                continue

            total = 0.0
            if node_id in graph and outcome_id in graph:
                for path in nx.all_simple_paths(graph, source=node_id, target=outcome_id, cutoff=max_path_length):
                    edge_count = len(path) - 1
                    if edge_count <= 0:
                        continue
                    path_weight = 1.0
                    for source_id, target_id in zip(path[:-1], path[1:]):
                        path_weight *= self._edge_score(graph, source_id, target_id)
                    total += path_weight * (tau ** max(edge_count - 1, 0))
            raw_scores[feature_key] = total

        positive_raw = [float(score) for score in raw_scores.values() if float(score) > 0.0]
        max_raw = max(positive_raw, default=0.0)
        max_kept = max(kept_counts.values(), default=0.0)

        adjusted_scores: dict[str, float] = {}
        for feature_key, score in raw_scores.items():
            if not included_flags.get(feature_key, False):
                adjusted_scores[feature_key] = 0.0
                continue
            path_component = (float(score) / max_raw) if max_raw > 0.0 else 0.0
            kept_component = (float(kept_counts.get(feature_key, 0.0)) / max_kept) if max_kept > 0.0 else 0.0
            # Evidence-aware smoothing: retain path dominance, reward retained coverage,
            # and avoid collapsing semantically eligible features to an exact zero.
            adjusted_scores[feature_key] = 0.05 + 0.75 * path_component + 0.20 * kept_component

        max_adjusted = max(adjusted_scores.values(), default=0.0)
        if max_adjusted <= 0.0:
            normalized = {feature_key: 0.0 for feature_key in raw_scores}
        else:
            normalized = {
                feature_key: (float(score) / max_adjusted if float(score) > 0.0 else 0.0)
                for feature_key, score in adjusted_scores.items()
            }
        return raw_scores, normalized, support_counts, {k: int(v) for k, v in kept_counts.items()}, included_flags

    def _feature_similarity(self, graph, feature_scores: dict[str, float]) -> tuple[list[str], np.ndarray]:
        retained_features = [
            (node_id, attrs["key"])
            for node_id, attrs in graph.nodes(data=True)
            if "Feature" in attrs.get("labels", []) and feature_scores.get(attrs["key"], 0.0) > 0
        ]
        feature_ids = [node_id for node_id, _ in retained_features]
        feature_keys = [feature_key for _, feature_key in retained_features]
        n_features = len(feature_ids)
        if n_features == 0:
            return [], np.zeros((0, 0), dtype=float)

        concept_weights: dict[str, dict[str, float]] = {}
        for feature_id in feature_ids:
            weights: dict[str, float] = {}
            for target_id in graph.successors(feature_id):
                target_labels = graph.nodes[target_id].get("labels", [])
                rel_type = graph[feature_id][target_id].get("rel_type")
                if "Concept" in target_labels and rel_type == "RELATES_TO":
                    weights[target_id] = float(graph[feature_id][target_id].get("weight", 1.0))
            concept_weights[feature_id] = weights

        matrix = np.zeros((n_features, n_features), dtype=float)
        for i, feature_i in enumerate(feature_ids):
            concepts_i = concept_weights[feature_i]
            for j, feature_j in enumerate(feature_ids):
                concepts_j = concept_weights[feature_j]
                shared = set(concepts_i) & set(concepts_j)
                if shared:
                    matrix[i, j] = sum(concepts_i[c] * concepts_j[c] for c in shared)

        if n_features > 0:
            diagonal = np.maximum(np.diag(matrix), 1.0)
            np.fill_diagonal(matrix, diagonal)
        return feature_keys, matrix

    @staticmethod
    def _choose_num_groups(matrix: np.ndarray, max_groups: int, eigengap_threshold: float) -> int | None:
        n_features = matrix.shape[0]
        if n_features < 2:
            return None
        off_diagonal = matrix.copy()
        np.fill_diagonal(off_diagonal, 0.0)
        if np.allclose(off_diagonal, 0.0):
            return None

        degrees = matrix.sum(axis=1)
        if np.any(degrees <= 0):
            return None

        d_inv_sqrt = np.diag(1.0 / np.sqrt(degrees))
        laplacian = np.eye(n_features) - d_inv_sqrt @ matrix @ d_inv_sqrt
        eigvals = np.sort(np.linalg.eigvalsh(laplacian))
        candidate_max = min(max_groups, n_features - 1)
        if candidate_max < 2:
            return None

        best_k = None
        best_gap = -np.inf
        for k in range(2, candidate_max + 1):
            gap = eigvals[k] - eigvals[k - 1]
            if gap > best_gap:
                best_gap = gap
                best_k = k
        if best_k is None or best_gap < eigengap_threshold:
            return None
        return best_k

    @staticmethod
    def _spectral_partition(
        feature_keys: list[str],
        matrix: np.ndarray,
        n_groups: int,
        stability_threshold: float,
    ) -> dict[str, int] | None:
        if SpectralClustering is None or normalized_mutual_info_score is None:
            raise ImportError("scikit-learn is required for grouped scoring. Install it with: pip install scikit-learn")

        clustering_0 = SpectralClustering(
            n_clusters=n_groups,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=0,
            n_init=20,
        )
        clustering_1 = SpectralClustering(
            n_clusters=n_groups,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=1,
            n_init=20,
        )
        labels_0 = clustering_0.fit_predict(matrix)
        labels_1 = clustering_1.fit_predict(matrix)
        stability = normalized_mutual_info_score(labels_0, labels_1)
        if stability < stability_threshold:
            return None

        cluster_sizes = np.bincount(labels_0, minlength=n_groups)
        if np.all(cluster_sizes <= 1):
            return None

        return {feature_key: int(label) for feature_key, label in zip(feature_keys, labels_0)}

    def score(
        self,
        group: bool = False,
        tau: float = 0.5,
        max_path_length: int = 4,
        max_groups: int = 6,
        eigengap_threshold: float = 0.05,
        stability_threshold: float = 0.8,
    ) -> tuple[dict[str, float], dict[str, float]]:
        graph = self._load_graph()
        has_feature_nodes = any("Feature" in attrs.get("labels", []) for _, attrs in graph.nodes(data=True))
        if not has_feature_nodes:
            raise ValueError(
                "No feature nodes were found for this dataset in Neo4j. Run kg.build() first, "
                "or check that --replace-dataset did not clear the graph without rebuilding it."
            )
        raw_scores, feature_scores, support_counts, kept_counts, included_flags = self._feature_scores(
            graph,
            tau=tau,
            max_path_length=max_path_length,
        )
        feature_weights = {feature_key: 1.0 - score for feature_key, score in feature_scores.items()}

        if not group:
            self.last_score_info = {
                "mode": "feature",
                "raw_feature_scores": raw_scores,
                "feature_scores": feature_scores,
                "feature_weights": feature_weights,
                "n_supporting_papers": support_counts,
                "n_kept_papers": kept_counts,
                "feature_included": included_flags,
            }
            return feature_weights, feature_scores

        feature_keys, similarity = self._feature_similarity(graph, feature_scores)
        n_groups = self._choose_num_groups(similarity, max_groups=max_groups, eigengap_threshold=eigengap_threshold)
        if n_groups is None:
            self.last_score_info = {
                "mode": "feature_fallback",
                "raw_feature_scores": raw_scores,
                "feature_scores": feature_scores,
                "feature_weights": feature_weights,
                "n_supporting_papers": support_counts,
                "n_kept_papers": kept_counts,
                "feature_included": included_flags,
                "reason": "no_stable_group_structure",
            }
            return feature_weights, feature_scores

        assignments = self._spectral_partition(
            feature_keys,
            similarity,
            n_groups=n_groups,
            stability_threshold=stability_threshold,
        )
        if assignments is None:
            self.last_score_info = {
                "mode": "feature_fallback",
                "raw_feature_scores": raw_scores,
                "feature_scores": feature_scores,
                "feature_weights": feature_weights,
                "n_supporting_papers": support_counts,
                "n_kept_papers": kept_counts,
                "feature_included": included_flags,
                "reason": "unstable_spectral_partition",
            }
            return feature_weights, feature_scores

        groups: dict[int, list[str]] = {}
        for feature_key, label in assignments.items():
            groups.setdefault(label, []).append(feature_key)

        sorted_groups = sorted(groups.items(), key=lambda item: min(item[1]))
        group_scores: dict[str, float] = {}
        group_weights: dict[str, float] = {}
        named_assignments: dict[str, str] = {}
        for index, (_, members) in enumerate(sorted_groups, start=1):
            group_name = f"group_{index}"
            score_value = float(np.mean([feature_scores[feature_key] for feature_key in members]))
            group_scores[group_name] = score_value
            group_weights[group_name] = 1.0 - score_value
            for feature_key in sorted(members):
                named_assignments[feature_key] = group_name

        self.last_score_info = {
            "mode": "group",
            "raw_feature_scores": raw_scores,
            "feature_scores": feature_scores,
            "feature_weights": feature_weights,
            "n_supporting_papers": support_counts,
            "n_kept_papers": kept_counts,
            "feature_included": included_flags,
            "similarity_matrix": similarity.tolist(),
            "similarity_features": feature_keys,
            "group_assignments": named_assignments,
            "group_scores": group_scores,
            "group_weights": group_weights,
        }
        return group_weights, group_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Neo4j knowledge graph from Stage 2 results.")
    parser.add_argument("--stage2", default=str(STAGE2_DEFAULT))
    parser.add_argument("--uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--username", default=os.environ.get("NEO4J_USERNAME", "neo4j"))
    parser.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD", "neo4j"))
    parser.add_argument("--database", default=os.environ.get("NEO4J_DATABASE", DEFAULT_DATABASE))
    parser.add_argument("--replace-dataset", action="store_true")
    parser.add_argument("--export-dir", default=None)
    args = parser.parse_args()

    with KnowledgeGraph.from_stage2_file(
        Path(args.stage2),
        uri=args.uri,
        username=args.username,
        password=args.password,
        database=args.database,
    ) as kg:
        kg.build(replace_dataset=args.replace_dataset)
        if args.export_dir:
            artifacts = kg.write_visualization_bundle(Path(args.export_dir))
            print(json.dumps(artifacts, indent=2))
    print(f"Built Neo4j knowledge graph from {args.stage2}")


if __name__ == "__main__":
    main()
