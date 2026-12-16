from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = DATA_ROOT / "TCGA_MULTI"
OUTPUT_ROOT = DATA_ROOT / "TCGA-PAN-CANCER"
SD_THRESHOLD = 3.5
BRCA_CLINICAL = (
    "paper_age_at_initial_pathologic_diagnosis",
    "race",
    "ethnicity",
    "paper_pathologic_stage",
    "paper_BRCA_Pathology",
    "paper_BRCA_Subtype_PAM50",
    "treatments_pharmaceutical_treatment_or_therapy",
    "treatments_radiation_treatment_or_therapy",
)


def build_brca(source_root: Path, clinical_path: Path) -> tuple[pd.DataFrame, dict]:
    source = source_root / "TCGA-BRCA" / "highdim_nested"
    patients = pd.read_csv(source / "patients.csv")
    with np.load(source / "expression.npz") as payload:
        values = payload["x"]
        genes = payload["genes"].astype(str)
    if len(patients) != len(values):
        raise ValueError("BRCA patient and expression rows differ")
    variance = np.nanvar(values, axis=0, ddof=1)
    ranking = np.lexsort((genes, -np.nan_to_num(variance, nan=-np.inf)))
    expression = pd.DataFrame(values[:, ranking], columns=genes[ranking])
    clinical = pd.read_excel(clinical_path, usecols=["patient", *BRCA_CLINICAL])
    clinical = clinical.rename(columns={"patient": "patient_id"}).drop_duplicates("patient_id")
    out = patients[["patient_id", "duration", "event"]].merge(
        clinical, on="patient_id", how="left", validate="one_to_one", sort=False
    )
    out = pd.concat([out.reset_index(drop=True), expression.reset_index(drop=True)], axis=1)
    return out, {
        "expression_source": str(source / "expression.npz"),
        "clinical_source": str(clinical_path),
        "selection": "top 3000 genes by expression variance",
        "n_expression_features": len(selected),
        "n_clinical_features": len(BRCA_CLINICAL),
    }


def build_sd_cohort(source_root: Path, cohort: str) -> tuple[pd.DataFrame, dict]:
    source = source_root / f"TCGA-{cohort}" / f"tcga_{cohort.lower()}_shared3000.csv"
    frame = pd.read_csv(source)
    genes = [column for column in frame if column not in {"duration", "event", "cohort"}]
    sd = frame[genes].std(axis=0, ddof=1)
    selected = sd.index[sd > SD_THRESHOLD].tolist()
    out = frame[["duration", "event", *selected]].copy()
    return out, {
        "expression_source": str(source),
        "selection": f"within-cohort expression SD > {SD_THRESHOLD:g}",
        "n_expression_features": len(selected),
        "n_clinical_features": 0,
    }


def build_coad(source_root: Path) -> tuple[pd.DataFrame, dict]:
    source = source_root / "TCGA-COAD" / "tcga_coad_sd3p50.csv"
    frame = pd.read_csv(source)
    return frame, {
        "expression_source": str(source),
        "selection": f"previously filtered at within-cohort expression SD > {SD_THRESHOLD:g}",
        "n_expression_features": len(frame.columns) - 2,
        "n_clinical_features": 0,
    }


def save_cohort(cohort: str, frame: pd.DataFrame, details: dict, output_root: Path) -> dict:
    cohort_root = output_root / cohort
    cohort_root.mkdir(parents=True, exist_ok=True)
    csv_path = cohort_root / f"{cohort.lower().replace('-', '_')}.csv"
    frame.to_csv(csv_path, index=False)
    summary = {
        "dataset": cohort,
        "n": len(frame),
        "events": int(frame["event"].sum()),
        "n_predictors": len(frame.columns) - 2 - int("patient_id" in frame),
        "csv": str(csv_path),
        **details,
    }
    (cohort_root / "metadata.json").write_text(json.dumps(summary, indent=2))
    config = {
        "dataset": cohort,
        "default_csv": str(csv_path),
        "outcome": {
            "name": "overall survival",
            "concept": "disease",
            "definition": f"overall survival in TCGA-{cohort.removeprefix('TCGA-')}",
            "concept_type": "disease",
            "aliases": ["overall survival"],
        },
        "non_feature_columns": ["duration", "event", "patient_id"],
    }
    (cohort_root / "dataset_config.json").write_text(json.dumps(config, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--clinical-path", type=Path, default=DATA_ROOT / "TCGA" / "clinical_data.xlsx")
    args = parser.parse_args()

    brca, brca_details = build_brca(args.source_root, args.clinical_path)
    kirc, kirc_details = build_sd_cohort(args.source_root, "KIRC")
    luad, luad_details = build_sd_cohort(args.source_root, "LUAD")
    coad, coad_details = build_coad(args.source_root)
    summaries = [
        save_cohort("TCGA-BRCA", brca, brca_details, args.output_root),
        save_cohort("TCGA-KIRC", kirc, kirc_details, args.output_root),
        save_cohort("TCGA-LUAD", luad, luad_details, args.output_root),
        save_cohort("TCGA-COAD", coad, coad_details, args.output_root),
    ]
    (args.output_root / "dataset_summary.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
