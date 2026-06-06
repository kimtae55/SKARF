#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from SurvSet.data import SurvLoader


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "RHC"
RAW_PATH = OUTPUT_DIR / "rhc_survset_raw.csv"
OUTPUT_PATH = OUTPUT_DIR / "rhc_baseline_imputed.csv"
METADATA_PATH = OUTPUT_DIR / "rhc_preprocess_metadata.json"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    loader = SurvLoader()
    raw = loader.load_dataset("rhc")["df"].copy()
    ref = loader.load_dataset("rhc")["ref"]
    raw.to_csv(RAW_PATH, index=False)

    df = raw.rename(columns={"time": "duration"}).copy()
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce").astype(int)
    df = df.drop(columns=["pid"], errors="ignore")

    feature_cols = [c for c in df.columns if c not in {"duration", "event"}]
    categorical_cols = [c for c in feature_cols if c.startswith("fac_")]
    numeric_cols = [c for c in feature_cols if c.startswith("num_")]
    missing_before = int(df[feature_cols].isna().sum().sum())

    for col in categorical_cols:
        mode = df[col].astype(str).mode(dropna=True)
        fill_value = "" if mode.empty else mode.iloc[0]
        df[col] = df[col].astype(str).replace({"nan": fill_value}).fillna(fill_value)

    for col in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        median = float(values.median()) if not values.dropna().empty else 0.0
        df[col] = values.fillna(median)

    missing_after = int(df.isna().sum().sum())
    df.to_csv(OUTPUT_PATH, index=False)

    metadata = {
        "source": "SurvSet",
        "reference_url": ref,
        "raw_shape": [int(raw.shape[0]), int(raw.shape[1])],
        "final_shape": [int(df.shape[0]), int(df.shape[1])],
        "feature_count": len(feature_cols),
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "missing_predictor_cells_before_imputation": missing_before,
        "missing_cells_after_imputation": missing_after,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved raw RHC data to: {RAW_PATH}")
    print(f"Saved imputed RHC baseline table to: {OUTPUT_PATH}")
    print(f"Saved metadata to: {METADATA_PATH}")


if __name__ == "__main__":
    main()
