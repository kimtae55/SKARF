#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "NKI70" / "nki70.RData"
OUTPUT_PATH = ROOT / "NKI70" / "nki70_baseline.csv"
METADATA_PATH = ROOT / "NKI70" / "nki70_preprocess_metadata.json"


def export_rdata_to_csv(raw_path: Path, csv_path: Path) -> None:
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise FileNotFoundError("Rscript is required to read nki70.RData but was not found on PATH.")

    cmd = [
        rscript,
        "-e",
        (
            "obj <- load(commandArgs(TRUE)[1]); "
            "if (!('nki70' %in% obj)) stop('Object nki70 not found in RData'); "
            "write.csv(nki70, commandArgs(TRUE)[2], row.names=FALSE)"
        ),
        str(raw_path),
        str(csv_path),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"NKI70 raw file not found at {RAW_PATH}")

    print(f"Loading raw NKI70 data from: {RAW_PATH}")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = Path(tmpdir) / "nki70.csv"
        export_rdata_to_csv(RAW_PATH, tmp_csv)
        df = pd.read_csv(tmp_csv)

    print(f"Raw shape: {df.shape[0]} rows x {df.shape[1]} columns")
    missing = {"time", "event"}.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required survival columns in nki70: {sorted(missing)}")

    df = df.rename(columns={"time": "duration"}).copy()
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce")
    df["event"] = pd.to_numeric(df["event"], errors="coerce").astype(int)
    df = df.dropna(subset=["duration", "event"]).copy()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    metadata = {
        "raw_path": str(RAW_PATH),
        "output_path": str(OUTPUT_PATH),
        "final_shape": [int(df.shape[0]), int(df.shape[1])],
        "missing_cells": int(df.isna().sum().sum()),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Saved analysis-ready NKI70 table to: {OUTPUT_PATH}")
    print(f"Final shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Total missing cells: {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
