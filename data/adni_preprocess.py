#!/usr/bin/env python3
"""Build ADNI baseline survival dataset with appended GWAS predictors.

Inputs:
- data/ADNI/ADNIMERGE.csv
- data/ADNI/ADNI_gwas_matrix_adsp_top76.csv

Output:
- data/ADNI/adni_baseline.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer

try:
    from missforest import MissForest
except ImportError:  # pragma: no cover
    MissForest = None


DATA_DIR = Path(__file__).resolve().parent / "ADNI"
ADNIMERGE_CSV = DATA_DIR / "ADNIMERGE.csv"
GWAS_CSV = DATA_DIR / "ADNI_gwas_matrix_adsp_top76.csv"
OUTPUT_CSV = DATA_DIR / "adni_baseline.csv"
OUTPUT_IMPUTED_CSV = DATA_DIR / "adni_baseline_imputed.csv"
OUTPUT_MISSINGNESS_CSV = DATA_DIR / "adni_baseline_missingness.csv"
DEFAULT_MAX_MISSING_FRAC = 0.40
BASELINE_CATEGORICAL_COLUMNS = ["PTGENDER", "PTETHCAT", "PTRACCAT", "PTMARRY"]

BASELINE_FEATURES = [
    "duration",
    "event",
    "ABETA_bl",
    "AGE",
    "PTGENDER",
    "PTEDUCAT",
    "PTETHCAT",
    "PTRACCAT",
    "PTMARRY",
    "APOE4",
    "FDG_bl",
    "CDRSB_bl",
    "ADAS11_bl",
    "ADAS13_bl",
    "MMSE_bl",
    "RAVLT_immediate_bl",
    "FAQ_bl",
    "MOCA_bl",
    "EcogPtMem_bl",
    "EcogPtLang_bl",
    "EcogPtVisspat_bl",
    "mPACCdigit_bl",
    "EcogPtPlan_bl",
    "EcogPtOrgan_bl",
    "EcogPtDivatt_bl",
    "EcogSPMem_bl",
    "EcogPtTotal_bl",
    "EcogSPLang_bl",
    "EcogSPVisspat_bl",
    "EcogSPPlan_bl",
    "EcogSPOrgan_bl",
    "EcogSPDivatt_bl",
    "EcogSPTotal_bl",
    "Ventricles_bl",
    "Hippocampus_bl",
    "WholeBrain_bl",
    "Entorhinal_bl",
    "Fusiform_bl",
    "MidTemp_bl",
    "ICV_bl",
    "RAVLT_learning_bl",
    "RAVLT_forgetting_bl",
    "RAVLT_perc_forgetting_bl",
    "LDELTOTAL_BL",
    "TRABSCOR_bl",
    "mPACCtrailsB_bl",
    "ADASQ4_bl",
    "PTAU_bl",
    "TAU_bl",
]

VALUE_REPLACEMENTS = {
    ">1700": 1700.0,
    "<200": 200.0,
    ">120": 120.0,
    "<8": 8.0,
    "Unknown": np.nan,
    "<80": 80.0,
}

NON_FEATURE_COLUMNS = {"PTID", "duration", "event"}
PLINK_METADATA_COLUMNS = {"FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE", "PTID_like"}


def normalize_ptid_from_adnimerge(series: pd.Series) -> pd.Series:
    series = series.astype(str).str.strip().str.upper()
    series = series.str.replace(r"^(\d{3})S(\d+)$", r"\1_S_\2", regex=True)
    series = series.str.replace(r"^(\d{3})[_-]?S[_-]?(\d+)$", r"\1_S_\2", regex=True)
    return series


def normalize_ptid_from_iid(series: pd.Series) -> pd.Series:
    series = series.astype(str).str.strip().str.upper()
    series = series.str.replace(r"^\d+_", "", regex=True)
    series = series.str.replace(r"^(\d{3})S(\d+)$", r"\1_S_\2", regex=True)
    series = series.str.replace(r"^(\d{3})[_-]?S[_-]?(\d+)$", r"\1_S_\2", regex=True)
    return series


def load_gwas_table(path: Path) -> pd.DataFrame:
    read_kwargs = {"low_memory": False}
    if path.suffix.lower() == ".tsv":
        df = pd.read_csv(path, sep="\t", **read_kwargs)
    else:
        df = pd.read_csv(path, **read_kwargs)

    if "PTID_like" in df.columns:
        out = df.copy()
        out["PTID_like"] = normalize_ptid_from_adnimerge(out["PTID_like"])
    elif "IID" in df.columns:
        out = df.copy()
        out["PTID_like"] = normalize_ptid_from_iid(out["IID"])
    else:
        raise ValueError(f"GWAS file is missing PTID_like/IID column: {path}")

    snp_cols = [col for col in out.columns if str(col).startswith("chr")]
    keep_cols = ["PTID_like"] + snp_cols
    out = out.loc[:, keep_cols].copy()
    out = out.drop_duplicates("PTID_like").copy()
    return out


def save_missingness_report(df: pd.DataFrame, output_path: Path) -> None:
    missing = pd.DataFrame(
        {
            "feature": df.columns,
            "n_rows": len(df),
            "n_non_missing": df.notna().sum(axis=0).astype(int).to_numpy(),
            "n_missing": df.isna().sum(axis=0).astype(int).to_numpy(),
            "missing_fraction": df.isna().mean(axis=0).astype(float).to_numpy(),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    missing.to_csv(output_path, index=False)


def build_survival_baseline(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["PTID"] = normalize_ptid_from_adnimerge(out["PTID"])
    out["DX_bl"] = out["DX_bl"].replace({"SMC": "CN", "LMCI": "MCI", "EMCI": "MCI"})
    out["DX"] = out["DX"].replace({"SMC": "CN", "LMCI": "MCI", "EMCI": "MCI"})

    out["event"] = 0
    out["duration"] = 0.0

    ptids_to_remove: set[str] = set()

    for ptid, exam_infos in out.groupby("PTID", sort=False):
        exam_infos = exam_infos.sort_values("Month_bl")
        baseline_rows = exam_infos[exam_infos["VISCODE"] == "bl"]
        if baseline_rows.empty:
            continue

        init_index = baseline_rows.index[0]
        init_state = str(baseline_rows.iloc[0]["DX_bl"]).strip()
        last_month = float(exam_infos.iloc[-1]["Month_bl"])
        found_event = False

        if init_state != "AD":
            for _, row in exam_infos.iterrows():
                if str(row["DX"]).strip() == "Dementia":
                    out.loc[init_index, "event"] = 1
                    event_month = float(row["Month_bl"])
                    if event_month == 0.0:
                        out.loc[init_index, "duration"] = 0.25
                        ptids_to_remove.add(ptid)
                    else:
                        out.loc[init_index, "duration"] = event_month
                    found_event = True
                    break

            if not found_event:
                out.loc[init_index, "event"] = 0
                if last_month == 0.0:
                    out.loc[init_index, "duration"] = 0.25
                    ptids_to_remove.add(ptid)
                else:
                    out.loc[init_index, "duration"] = last_month
        else:
            out.loc[init_index, "event"] = 0
            out.loc[init_index, "duration"] = 0.25 if last_month == 0.0 else last_month
            if last_month == 0.0:
                ptids_to_remove.add(ptid)

    out = out.loc[~out["PTID"].isin(ptids_to_remove)].copy()
    out = out[out["VISCODE"] == "bl"].copy()
    out = out[out["DX_bl"] != "AD"].copy()
    out = out.replace(VALUE_REPLACEMENTS)

    required = ["PTID"] + BASELINE_FEATURES
    missing = [col for col in required if col not in out.columns]
    if missing:
        raise ValueError(f"ADNIMERGE.csv is missing required columns: {missing}")

    out = out.loc[:, required].copy()
    return out


def coerce_feature_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    categorical_cols = {"PTID"} | set(BASELINE_CATEGORICAL_COLUMNS)
    for col in out.columns:
        if col in categorical_cols:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def impute_with_missforest(df: pd.DataFrame, max_iter: int, verbose: int) -> pd.DataFrame:
    feature_df = df.drop(columns=["PTID", "duration", "event"]).copy()
    categorical_original = [col for col in feature_df.columns if feature_df[col].dtype == object]
    numeric_original = [col for col in feature_df.columns if col not in categorical_original]

    if MissForest is None:
        out_features = feature_df.copy()
        if numeric_original:
            num_imputer = SimpleImputer(strategy="median")
            out_features.loc[:, numeric_original] = num_imputer.fit_transform(out_features[numeric_original])
        if categorical_original:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            out_features.loc[:, categorical_original] = cat_imputer.fit_transform(out_features[categorical_original])
        return pd.concat([df.loc[:, ["PTID", "duration", "event"]], out_features], axis=1)

    category_levels: dict[str, list[str]] = {}
    for col in categorical_original:
        levels = sorted(feature_df[col].dropna().astype(str).unique().tolist())
        category_levels[col] = levels
        level_to_code = {level: idx for idx, level in enumerate(levels)}
        encoded = feature_df[col].astype(str).map(level_to_code)
        encoded = encoded.where(feature_df[col].notna(), np.nan)
        feature_df[col] = encoded.astype(float)

    original_columns = feature_df.columns.tolist()
    safe_columns = [f"f_{idx}" for idx in range(len(original_columns))]
    rename_map = dict(zip(original_columns, safe_columns))
    reverse_map = dict(zip(safe_columns, original_columns))
    feature_df = feature_df.rename(columns=rename_map)
    categorical_cols = [rename_map[col] for col in categorical_original]
    missing_before = int(feature_df.isna().sum().sum())
    if missing_before == 0:
        return df.copy()

    imputer = MissForest(
        clf=RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        rgr=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        categorical=categorical_cols,
        max_iter=int(max_iter),
        verbose=int(verbose),
    )
    imputed_features = imputer.fit_transform(feature_df)
    imputed_features = imputed_features.rename(columns=reverse_map)
    for col in categorical_original:
        levels = category_levels[col]
        if not levels:
            continue
        codes = np.rint(pd.to_numeric(imputed_features[col], errors="coerce")).astype(int)
        codes = np.clip(codes, 0, len(levels) - 1)
        imputed_features[col] = pd.Categorical.from_codes(codes, categories=levels).astype(str)
    out = pd.concat([df.loc[:, ["PTID", "duration", "event"]], imputed_features], axis=1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ADNI baseline survival CSV with GWAS predictors.")
    parser.add_argument("--adnimerge-csv", type=str, default=str(ADNIMERGE_CSV))
    parser.add_argument("--gwas-csv", type=str, default=str(GWAS_CSV))
    parser.add_argument("--output-csv", type=str, default=str(OUTPUT_CSV))
    parser.add_argument("--output-imputed-csv", type=str, default=str(OUTPUT_IMPUTED_CSV))
    parser.add_argument("--output-missingness-csv", type=str, default=str(OUTPUT_MISSINGNESS_CSV))
    parser.add_argument("--max-missing-frac", type=float, default=DEFAULT_MAX_MISSING_FRAC)
    parser.add_argument("--missforest-max-iter", type=int, default=5)
    parser.add_argument("--missforest-verbose", type=int, default=1)
    args = parser.parse_args()

    adnimerge_path = Path(args.adnimerge_csv).expanduser().resolve()
    gwas_path = Path(args.gwas_csv).expanduser().resolve()
    output_path = Path(args.output_csv).expanduser().resolve()
    output_imputed_path = Path(args.output_imputed_csv).expanduser().resolve()
    output_missingness_path = Path(args.output_missingness_csv).expanduser().resolve()

    adnimerge_df = pd.read_csv(adnimerge_path, low_memory=False)
    print(f"{adnimerge_path.name}: rows={adnimerge_df.shape[0]}, cols={adnimerge_df.shape[1]}")
    baseline_unique = normalize_ptid_from_adnimerge(
        adnimerge_df.loc[adnimerge_df["VISCODE"] == "bl", "PTID"]
    ).nunique()
    print(f"ADNIMERGE unique baseline patients={baseline_unique}")

    gwas_df = load_gwas_table(gwas_path)
    print(f"{gwas_path.name}: rows={gwas_df.shape[0]}, cols={gwas_df.shape[1]}")

    baseline_df = build_survival_baseline(adnimerge_df)
    print(f"survival baseline rows before GWAS merge={baseline_df.shape[0]}")

    merged = baseline_df.merge(gwas_df, left_on="PTID", right_on="PTID_like", how="inner")
    merged = merged.drop(columns=["PTID_like"]).copy()

    clinical_cols = ["PTID"] + list(BASELINE_FEATURES)
    snp_cols = [col for col in merged.columns if col not in clinical_cols and col not in PLINK_METADATA_COLUMNS]
    merged = merged.loc[:, clinical_cols + snp_cols].copy()
    merged = coerce_feature_dtypes(merged)

    max_missing_frac = float(args.max_missing_frac)
    missing_frac = merged.isna().mean(axis=0)
    keep_mask = missing_frac <= max_missing_frac + 1e-12
    dropped_cols = missing_frac.index[~keep_mask].tolist()
    merged = merged.loc[:, keep_mask[keep_mask].index].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)

    missing_before = int(merged.isna().sum().sum())
    imputed = impute_with_missforest(
        merged,
        max_iter=int(args.missforest_max_iter),
        verbose=int(args.missforest_verbose),
    )
    missing_after = int(imputed.isna().sum().sum())
    output_imputed_path.parent.mkdir(parents=True, exist_ok=True)
    imputed.to_csv(output_imputed_path, index=False)

    print(f"max_missing_frac={max_missing_frac:.2f}")
    print(f"dropped_columns_gt_threshold={len(dropped_cols)}")
    if dropped_cols:
        print("dropped_column_names=" + ",".join(dropped_cols))
    print(f"final_rows={merged.shape[0]}")
    print(f"final_total_columns={merged.shape[1]}")
    print(f"final_predictors={merged.shape[1] - 3}")
    print(f"missing_values_before_imputation={missing_before}")
    print(f"missing_values_after_imputation={missing_after}")

    save_missingness_report(imputed, output_missingness_path)
    print(f"saved={output_path}")
    print(f"saved_imputed={output_imputed_path}")
    print(f"saved_missingness={output_missingness_path}")


if __name__ == "__main__":
    main()
