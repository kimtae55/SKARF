#!/usr/bin/env python3
"""Merge simulation shard CSVs and rebuild final outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from simulation import save_summary_csv, save_summary_png, summarize_dataframe


def find_shard_paths(shards_dir: Path, pattern: str) -> List[Path]:
    shard_paths = sorted(shards_dir.glob(pattern))
    if not shard_paths:
        raise FileNotFoundError(f"No shard CSVs matched pattern '{pattern}' in {shards_dir}.")
    return shard_paths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge shard CSVs from Slurm simulation jobs.")
    p.add_argument("--shards-dir", type=str, default="results/shards")
    p.add_argument("--pattern", type=str, default="simulation_raw_shard_*.csv")
    p.add_argument("--output-raw-csv", type=str, default="results/simulation_raw.csv")
    p.add_argument("--output-summary-csv", type=str, default="results/simulation_summary.csv")
    p.add_argument("--output-summary-png", type=str, default="results/simulation_summary.png")
    p.add_argument("--output-metadata", type=str, default="results/simulation_metadata.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    shards_dir = Path(args.shards_dir).expanduser().resolve()
    raw_path = Path(args.output_raw_csv).expanduser().resolve()
    summary_path = Path(args.output_summary_csv).expanduser().resolve()
    png_path = Path(args.output_summary_png).expanduser().resolve()
    metadata_path = Path(args.output_metadata).expanduser().resolve()

    shard_paths = find_shard_paths(shards_dir, args.pattern)
    shard_frames = [pd.read_csv(path) for path in shard_paths]
    merged = pd.concat(shard_frames, ignore_index=True)

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(raw_path, index=False)

    summary = summarize_dataframe(merged)
    save_summary_csv(summary, summary_path)
    saved_pngs = save_summary_png(summary, png_path)

    metadata = {
        "merged_from": [str(path) for path in shard_paths],
        "n_shards": len(shard_paths),
        "n_rows": int(len(merged)),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Merged raw CSV: {raw_path}")
    print(f"Summary CSV: {summary_path}")
    print("Summary figures:")
    for path in saved_pngs:
        print(path)
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
