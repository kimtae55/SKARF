#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "SUPPORT" / "support2_original.csv"
OUTPUT_PATH = ROOT / "SUPPORT" / "support_baseline_imputed.csv"
METADATA_PATH = ROOT / "SUPPORT" / "support_preprocess_metadata.json"
WEIGHTS_PATH = ROOT / "SUPPORT" / "direct_weights_from_llm.json"

SURVIVAL_COLUMNS = {
    "d.time": "duration",
    "death": "event",
}
DROP_COLUMNS = {
    "id",
    "hospdead",
    "slos",
    "sfdm2",
}


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"SUPPORT raw file not found at {RAW_PATH}")

    print(f"Loading raw SUPPORT data from: {RAW_PATH}")
    df = pd.read_csv(RAW_PATH, low_memory=False)
    print(f"Raw shape: {df.shape[0]} rows x {df.shape[1]} columns")

    missing = set(SURVIVAL_COLUMNS).difference(df.columns)
    if missing:
        raise ValueError(f"Missing required survival columns: {sorted(missing)}")

    df = df.rename(columns=SURVIVAL_COLUMNS).copy()
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce")
    df = df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns], errors="ignore")

    before_rows = int(df.shape[0])
    df = df.dropna(subset=["duration", "event"]).copy()
    df["event"] = df["event"].astype(int)

    feature_cols = [col for col in df.columns if col not in {"duration", "event"}]
    feature_df = df[feature_cols].copy()
    categorical_cols = [
        col for col in feature_cols
        if (
            pd.api.types.is_object_dtype(feature_df[col])
            or pd.api.types.is_bool_dtype(feature_df[col])
            or isinstance(feature_df[col].dtype, pd.CategoricalDtype)
        )
    ]
    missing_before = int(feature_df.isna().sum().sum())

    imputed_features = feature_df.copy()
    for col in feature_cols:
        if col in categorical_cols:
            mode = imputed_features[col].mode(dropna=True)
            fill_value = "" if mode.empty else mode.iloc[0]
            imputed_features[col] = imputed_features[col].fillna(fill_value).astype(str)
        else:
            numeric = pd.to_numeric(imputed_features[col], errors="coerce")
            fill_value = float(numeric.median()) if not numeric.dropna().empty else 0.0
            imputed_features[col] = numeric.fillna(fill_value)

    final_df = pd.concat(
        [df[["duration", "event"]].reset_index(drop=True), imputed_features.reset_index(drop=True)],
        axis=1,
    )
    missing_after = int(final_df.isna().sum().sum())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)

    neutral_weights = {
        "penalty_weights": {col: 1.0 for col in feature_cols},
        "feature_scores": {col: 0.0 for col in feature_cols},
        "note": "Placeholder neutral direct-weight file for SUPPORT. Replace with actual LLM-derived weights if running llm_ac or llm_rsf as true direct-weight benchmarks.",
    }
    WEIGHTS_PATH.write_text(json.dumps(neutral_weights, indent=2) + "\n")

    metadata = {
        "raw_path": str(RAW_PATH),
        "output_path": str(OUTPUT_PATH),
        "weights_path": str(WEIGHTS_PATH),
        "raw_shape": [int(before_rows), int(pd.read_csv(RAW_PATH, nrows=1).shape[1])],
        "final_shape": [int(final_df.shape[0]), int(final_df.shape[1])],
        "feature_columns": feature_cols,
        "categorical_columns": categorical_cols,
        "missing_predictor_cells_before_imputation": missing_before,
        "missing_cells_after_imputation": missing_after,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved analysis-ready SUPPORT table to: {OUTPUT_PATH}")
    print(f"Saved placeholder direct weights to: {WEIGHTS_PATH}")
    print(f"Final shape: {final_df.shape[0]} rows x {final_df.shape[1]} columns")
    print(f"Missing cells after imputation: {missing_after}")


if __name__ == "__main__":
    main()
