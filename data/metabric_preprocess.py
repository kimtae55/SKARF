#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "METABRIC" / "METABRIC_RNA_Mutation.csv"
OUTPUT_PATH = ROOT / "METABRIC" / "metabric_baseline_imputed.csv"
METADATA_PATH = ROOT / "METABRIC" / "metabric_preprocess_metadata.json"

SURVIVAL_COLUMNS = {
    "overall_survival_months": "duration",
    "overall_survival": "event",
}
DROP_COLUMNS = {
    "patient_id",
    "death_from_cancer",
}


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"METABRIC raw file not found at {RAW_PATH}")

    print(f"Loading raw METABRIC data from: {RAW_PATH}")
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
    missing_frac = df[feature_cols].isna().mean()
    keep_feature_cols = [col for col in feature_cols if float(missing_frac[col]) <= 0.50]
    dropped_feature_cols = sorted(set(feature_cols).difference(keep_feature_cols))
    if dropped_feature_cols:
        print(f"Dropping {len(dropped_feature_cols)} columns with >50% missingness.")

    df = df[["duration", "event"] + keep_feature_cols].copy()
    feature_df = df[keep_feature_cols].copy()

    categorical_cols = [
        col for col in keep_feature_cols
        if (
            pd.api.types.is_object_dtype(feature_df[col])
            or pd.api.types.is_bool_dtype(feature_df[col])
            or isinstance(feature_df[col].dtype, pd.CategoricalDtype)
        )
    ]
    missing_before = int(feature_df.isna().sum().sum())
    print(f"Rows after dropping missing survival targets: {df.shape[0]} (removed {before_rows - df.shape[0]})")
    print(f"Predictor columns retained: {len(keep_feature_cols)}")
    print(f"Missing predictor cells before imputation: {missing_before}")

    if missing_before > 0:
        imputed_features = feature_df.copy()
        for col in keep_feature_cols:
            if col in categorical_cols:
                mode = imputed_features[col].mode(dropna=True)
                fill_value = "" if mode.empty else mode.iloc[0]
                imputed_features[col] = imputed_features[col].fillna(fill_value).astype(str)
            else:
                numeric = pd.to_numeric(imputed_features[col], errors="coerce")
                fill_value = float(numeric.median()) if not numeric.dropna().empty else 0.0
                imputed_features[col] = numeric.fillna(fill_value)
    else:
        imputed_features = feature_df

    final_df = pd.concat([df[["duration", "event"]].reset_index(drop=True), imputed_features.reset_index(drop=True)], axis=1)
    missing_after = int(final_df.isna().sum().sum())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)

    metadata = {
        "raw_path": str(RAW_PATH),
        "output_path": str(OUTPUT_PATH),
        "raw_shape": [int(before_rows), int(pd.read_csv(RAW_PATH, low_memory=False, nrows=1).shape[1])],
        "final_shape": [int(final_df.shape[0]), int(final_df.shape[1])],
        "dropped_feature_columns": dropped_feature_cols,
        "categorical_columns": categorical_cols,
        "missing_predictor_cells_before_imputation": missing_before,
        "missing_cells_after_imputation": missing_after,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved analysis-ready METABRIC table to: {OUTPUT_PATH}")
    print(f"Final shape: {final_df.shape[0]} rows x {final_df.shape[1]} columns")
    print(f"Missing cells after imputation: {missing_after}")


if __name__ == "__main__":
    main()
