from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE_CSV = ROOT / "tcga_brca_clinical_mrna_base.csv"
OUTPUT_CSV = ROOT / "tcga_brca_clinical_mrna_random50.csv"
OUTPUT_JSON = ROOT / "tcga_brca_clinical_mrna_random50_metadata.json"

RANDOM_STATE = 2026
TOP_K = 50

CLINICAL_FEATURES = [
    "paper_age_at_initial_pathologic_diagnosis",
    "race",
    "ethnicity",
    "paper_pathologic_stage",
    "paper_BRCA_Pathology",
    "paper_BRCA_Subtype_PAM50",
    "treatments_pharmaceutical_treatment_or_therapy",
    "treatments_radiation_treatment_or_therapy",
]

OUTCOME_COLUMNS = ["duration", "event"]


def _mrna_columns(df: pd.DataFrame) -> list[str]:
    excluded = set(CLINICAL_FEATURES) | set(OUTCOME_COLUMNS)
    return [col for col in df.columns if col not in excluded]


def build_random50_dataset() -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(BASE_CSV)
    mrna_columns = _mrna_columns(df)
    rng = np.random.default_rng(RANDOM_STATE)
    selected = sorted(rng.choice(mrna_columns, size=TOP_K, replace=False).tolist())

    final_columns = [*CLINICAL_FEATURES, *OUTCOME_COLUMNS, *selected]
    out = df[final_columns].copy()
    if out.isna().any().any():
        missing = out.isna().sum()
        raise ValueError(f"Output dataset has missing values: {missing[missing > 0].to_dict()}")

    metadata = {
        "base_csv": str(BASE_CSV.name),
        "output_csv": str(OUTPUT_CSV.name),
        "selection_method": "random_mrna_subset",
        "random_state": RANDOM_STATE,
        "n_random_mrna": TOP_K,
        "n_samples": int(out.shape[0]),
        "n_total_columns": int(out.shape[1]),
        "n_feature_columns": int(out.shape[1] - 2),
        "n_clinical_features": len(CLINICAL_FEATURES),
        "selected_mrna": selected,
    }
    return out, metadata


def main() -> None:
    out, metadata = build_random50_dataset()
    out.to_csv(OUTPUT_CSV, index=False)
    OUTPUT_JSON.write_text(json.dumps(metadata, indent=2))
    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_JSON}")
    print(f"shape={out.shape}")
    print(f"n_features={out.shape[1] - 2}")
    print(f"any_missing={bool(out.isna().any().any())}")


if __name__ == "__main__":
    main()
