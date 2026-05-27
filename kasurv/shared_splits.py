from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


def test_size_label(test_size: float) -> str:
    return f"{float(test_size):.2f}".rstrip("0").rstrip(".")


def split_file_path(split_root: Path, dataset: str, test_size: float, tag: str) -> Path:
    return split_root / str(dataset).lower() / f"test_size_{test_size_label(test_size)}" / f"{tag}.json"


def get_or_create_split_indices(
    *,
    split_root: Path,
    dataset: str,
    n_samples: int,
    event: np.ndarray,
    test_size: float,
    seed: int,
    tag: str,
) -> tuple[np.ndarray, np.ndarray, Path]:
    path = split_file_path(split_root, dataset, test_size, tag)
    if path.exists():
        payload = json.loads(path.read_text())
        cached_test_size = payload.get("test_size")
        if cached_test_size is not None and abs(float(cached_test_size) - float(test_size)) < 1e-12:
            train_idx = np.asarray(payload["train_idx"], dtype=int)
            test_idx = np.asarray(payload["test_idx"], dtype=int)
            return train_idx, test_idx, path

    indices = np.arange(int(n_samples), dtype=int)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=float(test_size),
        random_state=int(seed),
        stratify=np.asarray(event, dtype=int),
    )
    train_idx = np.asarray(train_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    payload = {
        "dataset": str(dataset).upper(),
        "n_samples": int(n_samples),
        "test_size": float(test_size),
        "seed": int(seed),
        "tag": str(tag),
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return train_idx, test_idx, path
