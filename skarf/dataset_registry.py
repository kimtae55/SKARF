"""Built-in dataset metadata, feature aliases, and local data-path resolution.

Retrieval and verification use these definitions to map predictor names to
biomedical search terms and to the prespecified survival endpoint. Dataset
Configurations and annotations are bundled under ``skarf/resources``;
patient-level CSVs remain external inputs.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

# Metadata ships with the package so ``build(..., csv_path=...)`` works even
# when only the SKARF package is checked out. Patient-level CSVs remain external.
DATA_ROOT = Path(os.environ.get("SKARF_METADATA_ROOT", Path(__file__).resolve().parent / "resources"))
SUPPORTED_DATASETS = [
    "ADNI",
    "METABRIC",
    "NKI70",
    "TCGA",
    "TCGA-BRCA",
    "TCGA-KIRC",
    "TCGA-LUAD",
    "TCGA-LUSC",
    "TCGA-HNSC",
    "TCGA-COAD",
    "TCGA-CRC",
    "TCGA-BLCA",
    "TCGA-STAD",
    "TCGA-LIHC",
    "TCGA-OV",
    "TCGA-LGG",
    "TCGA-PAN-CANCER",
    "SUPPORT",
    "RHC",
]
TCGA_MRNA_ANNOTATION_PATH = DATA_ROOT / "TCGA" / "tcga_mrna_feature_annotations.json"
TCGA_ENSEMBL_SYMBOL_CACHE = DATA_ROOT / "agent_generated_priors" / "ensembl_symbol_cache.json"
ADNI_SNP_ANNOTATION_PATH = DATA_ROOT / "ADNI" / "adni_snp_annotations.json"
NKI70_FEATURE_ANNOTATION_PATH = DATA_ROOT / "NKI70" / "nki70_feature_annotations.json"


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _concept_id(dataset: str, name: str, concept_type: str) -> str:
    return f"dataset:{dataset}:concept:{_slugify(concept_type)}:{_slugify(name)}"


def _default_aliases(feature_key: str, name: str, extra: list[str] | None = None) -> list[str]:
    values = [feature_key, name]
    if extra:
        values.extend(extra)
    seen: set[str] = set()
    out: list[str] = []
    for item in values:
        if not item:
            continue
        key = str(item).strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(str(item))
    return out


def _load_json_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        return {}
    return {str(key): dict(value) for key, value in payload.items() if isinstance(value, dict)}


def _annotation_terms(annotation: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for key in ("rsid", "gene", "nearest_gene", "locus", "mapped_trait", "name"):
        value = annotation.get(key)
        if value:
            terms.append(str(value))
    for key in ("aliases", "genes"):
        values = annotation.get(key)
        if isinstance(values, list):
            terms.extend(str(value) for value in values if value)
    return terms


def _config_path(dataset: str) -> Path:
    dataset = str(dataset).upper()
    if dataset == "TCGA-PAN-CANCER":
        return DATA_ROOT / "TCGA-PAN-CANCER" / "dataset_config.json"
    if dataset.startswith("TCGA-") and (DATA_ROOT / "TCGA_MULTI" / dataset).exists():
        sd2_config = DATA_ROOT / "TCGA_MULTI" / dataset / "dataset_config_sd2p00.json"
        if sd2_config.exists():
            return sd2_config
        sd1_config = DATA_ROOT / "TCGA_MULTI" / dataset / "dataset_config_sd1p50.json"
        if sd1_config.exists():
            return sd1_config
        sd_config = DATA_ROOT / "TCGA_MULTI" / dataset / "dataset_config_sd3p50.json"
        if sd_config.exists():
            return sd_config
        return DATA_ROOT / "TCGA_MULTI" / dataset / "dataset_config.json"
    return DATA_ROOT / dataset / "dataset_config.json"


@lru_cache(maxsize=None)
def _load_config(dataset: str) -> dict[str, Any]:
    path = _config_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset config: {path}")
    payload = json.loads(path.read_text())
    payload["dataset"] = str(payload.get("dataset") or dataset).upper()
    return payload


def dataset_names() -> list[str]:
    return list(SUPPORTED_DATASETS)


def default_data_path(dataset: str) -> Path:
    cfg = _load_config(dataset)
    return Path(cfg["default_csv"])


def _read_columns(csv_path: str | Path) -> list[str]:
    return pd.read_csv(csv_path, nrows=1, low_memory=False).columns.tolist()


def _feature_columns_from_config(cfg: dict[str, Any], csv_path: str | Path) -> list[str]:
    non_feature = set(cfg.get("non_feature_columns", []))
    cols = _read_columns(csv_path)
    return [col for col in cols if col not in non_feature]


def model_feature_columns(dataset: str, csv_path: str | Path | None = None) -> list[str]:
    cfg = _load_config(dataset)
    path = csv_path or default_data_path(dataset)
    return _feature_columns_from_config(cfg, path)


def _adni_feature_spec(column: str, cfg: dict[str, Any]) -> dict[str, Any]:
    curated = cfg.get("curated_feature_specs", {})
    if column in curated:
        spec = curated[column]
        aliases = _default_aliases(column, spec["name"], spec.get("aliases"))
        return {
            "name": spec["name"],
            "definition": spec["definition"],
            "concept_type": spec["concept_type"],
            "feature_to_concept_relation": spec["feature_to_concept_relation"],
            "stage1_name": spec["name"],
            "stage1_concept": spec.get("concept"),
            "aliases": aliases,
        }
    snp_rule = cfg.get("dynamic_rules", {}).get("snp_columns", {})
    if column.startswith(str(snp_rule.get("prefix", "chr"))):
        annotation = _load_json_map(ADNI_SNP_ANNOTATION_PATH).get(column, {})
        annotation_terms = _annotation_terms(annotation)
        preferred_name = str(annotation.get("rsid") or annotation.get("gene") or annotation.get("nearest_gene") or column)
        definition = str(snp_rule["definition_template"]).format(column=column, name=column)
        if annotation_terms:
            definition = f"{definition}; annotated aliases: {', '.join(annotation_terms[:8])}"
        return {
            "name": preferred_name,
            "definition": definition,
            "concept_type": snp_rule["concept_type"],
            "feature_to_concept_relation": snp_rule["feature_to_concept_relation"],
            "stage1_name": preferred_name,
            "stage1_concept": "gene" if annotation.get("gene") and not annotation.get("rsid") else snp_rule.get("concept"),
            "aliases": _default_aliases(
                column,
                preferred_name,
                [
                    column,
                    *annotation_terms,
                    *[f"{term} Alzheimer's disease" for term in annotation_terms[:4]],
                    *[f"{term} Alzheimer disease" for term in annotation_terms[:4]],
                ],
            ),
        }
    raise KeyError(f"No ADNI feature specification for column: {column}")


def _humanize_column(column: str) -> str:
    text = column.replace("_mut", " mutation")
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _looks_like_gene_symbol(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9.\-]+", value)) and not any(ch.isspace() for ch in value)


def _metabric_feature_spec(column: str, cfg: dict[str, Any]) -> dict[str, Any]:
    curated = cfg.get("curated_feature_specs", {})
    if column in curated:
        spec = curated[column]
        return {
            "name": spec["name"],
            "definition": spec["definition"],
            "concept_type": spec["concept_type"],
            "feature_to_concept_relation": spec["feature_to_concept_relation"],
            "stage1_name": spec["name"],
            "stage1_concept": None,
            "aliases": _default_aliases(column, spec["name"], spec.get("aliases")),
        }
    rules = cfg.get("dynamic_rules", {})
    mutation_suffix = str(rules.get("mutation_suffix", "_mut"))
    if column.endswith(mutation_suffix):
        token = column[: -len(mutation_suffix)].upper()
        name = f"{token} mutation"
        rule = rules["mutation"]
        return {
            "name": name,
            "definition": str(rule["definition_template"]).format(name=token, column=column),
            "concept_type": rule["concept_type"],
            "feature_to_concept_relation": rule["feature_to_concept_relation"],
            "stage1_name": token,
            "stage1_concept": "gene",
            "aliases": _default_aliases(
                column,
                name,
                [
                    token,
                    f"{token} mutated",
                    f"{token} mutation",
                    f"{token} breast cancer",
                    f"{token} breast cancer mutation",
                ],
            ),
        }
    token = column.upper() if _looks_like_gene_symbol(column) else _humanize_column(column)
    name = f"{token} expression"
    rule = rules["default_expression"]
    return {
        "name": name,
        "definition": str(rule["definition_template"]).format(name=token, column=column),
        "concept_type": rule["concept_type"],
        "feature_to_concept_relation": rule["feature_to_concept_relation"],
        "stage1_name": token,
        "stage1_concept": "gene" if _looks_like_gene_symbol(column) else None,
        "aliases": _default_aliases(
            column,
            name,
            [
                token,
                f"{token} expression",
                f"{token} breast cancer",
                f"{token} breast cancer expression",
                f"{token} prognosis",
                f"{token} survival",
            ],
        ),
    }


def _looks_like_probe_identifier(value: str, cfg: dict[str, Any]) -> bool:
    rules = cfg.get("dynamic_rules", {})
    value_upper = str(value).upper()
    for prefix in rules.get("probe_prefixes", []):
        if value_upper.startswith(str(prefix).upper()):
            return True
    for pattern in rules.get("probe_regexes", []):
        if re.fullmatch(pattern, value_upper):
            return True
    return False


def _normalize_nki70_label(column: str, cfg: dict[str, Any]) -> tuple[str, str, str, list[str], str | None]:
    annotation = _load_json_map(NKI70_FEATURE_ANNOTATION_PATH).get(column, {})
    if annotation:
        gene = str(annotation.get("gene") or column).strip()
        aliases = _annotation_terms(annotation)
        if gene.upper().startswith("NKI70 "):
            return gene, f"transcript probe {gene}", "transcript_probe", aliases, None
        return gene, f"{gene} expression", "gene_expression", aliases, "gene"
    if _looks_like_probe_identifier(column, cfg):
        label = column.upper()
        probe_aliases = [label]
        if label.endswith("_RC"):
            probe_aliases.append(label[: -len("_RC")])
        probe_aliases.append(f"{label} transcript")
        return label, f"transcript probe {label}", "transcript_probe", probe_aliases, None
    label = column.replace(".AKAP2", "-AKAP2").replace(".1", "").upper()
    gene_aliases = [label, f"{label} expression"]
    if "ORF" in label:
        gene_aliases.append(label.replace("ORF", " orf "))
    return label, f"{label} expression", "gene_expression", gene_aliases, "gene"


def _nki70_feature_spec(column: str, cfg: dict[str, Any]) -> dict[str, Any]:
    curated = cfg.get("curated_feature_specs", {})
    if column in curated:
        spec = curated[column]
        return {
            "name": spec["name"],
            "definition": spec["definition"],
            "concept_type": spec["concept_type"],
            "feature_to_concept_relation": spec["feature_to_concept_relation"],
            "stage1_name": spec["name"],
            "stage1_concept": None,
            "aliases": _default_aliases(column, spec["name"], spec.get("aliases")),
            "nki70_kind": "curated_clinical",
        }
    token, name, concept_type, extra_aliases, stage1_concept = _normalize_nki70_label(column, cfg)
    rule = cfg.get("dynamic_rules", {})[concept_type]
    return {
        "name": name,
        "definition": str(rule["definition_template"]).format(name=name, column=column),
        "concept_type": rule["concept_type"],
        "feature_to_concept_relation": rule["feature_to_concept_relation"],
        "stage1_name": token,
        "stage1_concept": stage1_concept,
        "aliases": _default_aliases(column, name, extra_aliases),
        "nki70_kind": "probe_like" if concept_type == "transcript_probe" else "gene_expression",
    }


def _normalize_tcga_mirna_label(column: str) -> tuple[str, str, list[str]]:
    raw = str(column)
    name = raw
    if raw.lower().startswith("hsa-mir-"):
        name = "miR-" + raw[len("hsa-mir-") :]
    elif raw.lower().startswith("hsa-let-"):
        name = "let-" + raw[len("hsa-let-") :]
    aliases = [raw, raw.replace("hsa-", ""), name, f"{name} expression"]
    return raw, f"{name} expression", aliases


@lru_cache(maxsize=None)
def _load_tcga_mrna_annotations() -> dict[str, dict[str, Any]]:
    if not TCGA_MRNA_ANNOTATION_PATH.exists():
        return {}
    try:
        payload = json.loads(TCGA_MRNA_ANNOTATION_PATH.read_text())
    except Exception:
        return {}
    annotations = payload.get("annotations", payload)
    if not isinstance(annotations, dict):
        return {}
    return {str(key): dict(value or {}) for key, value in annotations.items() if isinstance(value, dict)}


@lru_cache(maxsize=None)
def _load_tcga_ensembl_symbols() -> dict[str, str]:
    if not TCGA_ENSEMBL_SYMBOL_CACHE.exists():
        return {}
    try:
        payload = json.loads(TCGA_ENSEMBL_SYMBOL_CACHE.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value).strip() for key, value in payload.items() if isinstance(value, str) and value.strip()}


def _tcga_feature_spec(column: str, cfg: dict[str, Any]) -> dict[str, Any]:
    curated = cfg.get("curated_feature_specs", {})
    if column in curated:
        spec = curated[column]
        return {
            "name": spec["name"],
            "definition": spec["definition"],
            "concept_type": spec["concept_type"],
            "feature_to_concept_relation": spec["feature_to_concept_relation"],
            "stage1_name": spec["name"],
            "stage1_concept": spec.get("concept"),
            "aliases": _default_aliases(column, spec["name"], spec.get("aliases")),
            "knowledge_augment": bool(spec.get("knowledge_augment", True)),
        }
    dynamic_rules = cfg.get("dynamic_rules", {})
    if "mrna_expression" not in dynamic_rules:
        dynamic_rules = {
            **dynamic_rules,
            "mrna_expression": {
                "concept_type": "gene_expression",
                "feature_to_concept_relation": "measures",
                "definition_template": "mRNA expression measurement for {name} in the TCGA cohort",
            },
        }
    raw = str(column)
    if raw.lower().startswith("hsa-"):
        raw, name, extra_aliases = _normalize_tcga_mirna_label(column)
        rule = dynamic_rules["mirna_expression"]
        stage1_concept = "microRNA"
        definition = ""
        stage1_name = raw
    else:
        stable_id = raw.split(".", 1)[0]
        annotations = _load_tcga_mrna_annotations()
        annotation = annotations.get(raw) or annotations.get(stable_id) or {}
        gene_symbol = str(annotation.get("gene_symbol") or _load_tcga_ensembl_symbols().get(stable_id) or "").strip()
        gene_name = str(annotation.get("gene_name") or "").strip()
        if gene_symbol and gene_symbol.lower() != "unknown":
            name = f"{gene_symbol} expression"
            if gene_name and gene_name.lower() != "unknown" and gene_name.lower() != gene_symbol.lower():
                definition_name = f"{gene_symbol} ({gene_name})"
            else:
                definition_name = gene_symbol
            definition = str(
                annotation.get("definition")
                or f"mRNA expression measurement for {definition_name}, encoded by Ensembl gene {stable_id}, in the {cfg.get('dataset', 'TCGA')} cohort"
            )
            annotation_aliases = [str(item) for item in list(annotation.get("aliases", []) or [])]
            extra_aliases = [
                raw,
                stable_id,
                gene_symbol,
                f"{gene_symbol} gene",
                f"{gene_symbol} expression",
                gene_name,
                f"{gene_name} expression" if gene_name else "",
                *annotation_aliases,
            ]
            stage1_name = gene_symbol
        else:
            name = f"{stable_id} expression"
            definition = ""
            extra_aliases = [raw, stable_id, name]
            stage1_name = stable_id
        rule = dynamic_rules["mrna_expression"]
        stage1_concept = "gene"
    return {
        "name": name,
        "definition": definition or str(rule["definition_template"]).format(name=name, column=column),
        "concept_type": rule["concept_type"],
        "feature_to_concept_relation": rule["feature_to_concept_relation"],
        "stage1_name": stage1_name if not raw.lower().startswith("hsa-") else raw,
        "stage1_concept": stage1_concept,
        "aliases": _default_aliases(column, name, extra_aliases),
    }


def _support_feature_spec(column: str, cfg: dict[str, Any]) -> dict[str, Any]:
    curated = cfg.get("curated_feature_specs", {})
    if column not in curated:
        raise KeyError(f"No SUPPORT feature specification for column: {column}")
    spec = curated[column]
    return {
        "name": spec["name"],
        "definition": spec["definition"],
        "concept_type": spec["concept_type"],
        "feature_to_concept_relation": spec["feature_to_concept_relation"],
        "stage1_name": spec["name"],
        "stage1_concept": spec.get("concept"),
        "aliases": _default_aliases(column, spec["name"], spec.get("aliases")),
        "knowledge_augment": bool(spec.get("knowledge_augment", True)),
    }


def _rhc_feature_spec(column: str, cfg: dict[str, Any]) -> dict[str, Any]:
    curated = cfg.get("curated_feature_specs", {})
    if column not in curated:
        raise KeyError(f"No RHC feature specification for column: {column}")
    spec = curated[column]
    return {
        "name": spec["name"],
        "definition": spec["definition"],
        "concept_type": spec["concept_type"],
        "feature_to_concept_relation": spec["feature_to_concept_relation"],
        "stage1_name": spec["name"],
        "stage1_concept": spec.get("concept"),
        "aliases": _default_aliases(column, spec["name"], spec.get("aliases")),
        "knowledge_augment": bool(spec.get("knowledge_augment", True)),
    }


def _feature_spec(dataset: str, column: str, cfg: dict[str, Any]) -> dict[str, Any]:
    dataset = str(dataset).upper()
    if dataset == "ADNI":
        return _adni_feature_spec(column, cfg)
    if dataset == "METABRIC":
        return _metabric_feature_spec(column, cfg)
    if dataset == "NKI70":
        return _nki70_feature_spec(column, cfg)
    if dataset.startswith("TCGA"):
        return _tcga_feature_spec(column, cfg)
    if dataset == "SUPPORT":
        return _support_feature_spec(column, cfg)
    if dataset == "RHC":
        return _rhc_feature_spec(column, cfg)
    raise ValueError(f"Unsupported dataset: {dataset}")


def stage1_dataset(dataset: str, csv_path: str | Path | None = None) -> dict:
    dataset = str(dataset).upper()
    cfg = _load_config(dataset)
    path = csv_path or default_data_path(dataset)
    features: dict[str, dict[str, Any]] = {}
    selected_columns = set(model_feature_columns(dataset, path))
    for col in _feature_columns_from_config(cfg, path):
        if col not in selected_columns:
            continue
        spec = _feature_spec(dataset, col, cfg)
        if not bool(spec.get("knowledge_augment", True)):
            continue
        features[col] = {
            "name": spec["stage1_name"],
            "concept": spec["stage1_concept"],
            "definition": spec["definition"],
            "aliases": list(spec["aliases"]),
            "debug_kind": spec.get("nki70_kind"),
            "display_name": spec.get("name"),
        }
    outcome = cfg["outcome"]
    return {
        "outcome": {
            "name": outcome["name"],
            "concept": outcome["concept"],
            "definition": outcome.get("definition"),
            "aliases": list(outcome.get("aliases", [])),
        },
        "features": features,
    }


def stage2_definitions(dataset: str, csv_path: str | Path | None = None) -> dict:
    dataset = str(dataset).upper()
    cfg = _load_config(dataset)
    path = csv_path or default_data_path(dataset)
    features: dict[str, dict[str, Any]] = {}
    outcome = cfg["outcome"]
    outcome_id = _concept_id(dataset, outcome["name"], outcome["concept_type"])
    concept_bank: list[dict[str, Any]] = [
        {
            "id": outcome_id,
            "name": outcome["name"],
            "type": outcome["concept_type"],
            "aliases": list(outcome.get("aliases", [])),
        }
    ]
    selected_columns = set(model_feature_columns(dataset, path))
    for col in _feature_columns_from_config(cfg, path):
        if col not in selected_columns:
            continue
        spec = _feature_spec(dataset, col, cfg)
        if not bool(spec.get("knowledge_augment", True)):
            continue
        concept_id = _concept_id(dataset, spec["name"], spec["concept_type"])
        features[col] = {
            "name": spec["name"],
            "definition": spec["definition"],
            "concept_type": spec["concept_type"],
            "feature_to_concept_relation": spec["feature_to_concept_relation"],
            "canonical_concept_id": concept_id,
            "aliases": spec["aliases"],
            "debug_kind": spec.get("nki70_kind"),
        }
        concept_bank.append(
            {
                "id": concept_id,
                "name": spec["name"],
                "type": spec["concept_type"],
                "aliases": spec["aliases"],
            }
        )
    return {
        "outcome": {
            "name": outcome["name"],
            "definition": outcome["definition"],
            "concept_type": outcome["concept_type"],
            "canonical_concept_id": outcome_id,
            "aliases": list(outcome.get("aliases", [])),
        },
        "features": features,
        "concept_bank": concept_bank,
    }
