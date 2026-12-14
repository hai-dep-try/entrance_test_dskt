"""Feature set construction and domain-shift alignment."""

from typing import List, Optional
import pandas as pd

from src.configs.dataset_configs import (
    ALL27_FEATURES,
    BASE_FEATURES,
    C1_FEATURES,
    C3_FEATURES,
    ID_COLS,
    RAW_VOL_FEATURES,
    TARGET_COLS,
)

FORBIDDEN_COLS = set(ID_COLS) | set(TARGET_COLS)


def get_feature_columns(df: pd.DataFrame, feature_set: str) -> List[str]:
    """Return exact feature column names for C1, C2a, C2b, C3, C4, C5, or All27."""
    key = feature_set.strip()
    if key == "C1":
        return list(C1_FEATURES)
    if key == "C2a":
        return [c for c in df.columns if c not in FORBIDDEN_COLS]
    if key == "C2b":
        raw_set = set(RAW_VOL_FEATURES)
        return [c for c in df.columns if c not in FORBIDDEN_COLS and c not in raw_set]
    if key == "C3":
        return list(C3_FEATURES)
    if key in {"C4", "C5"}:
        return list(BASE_FEATURES)
    if key == "All27":
        return list(ALL27_FEATURES)
    raise ValueError(f"Unknown feature_set: '{feature_set}'")


def build_feature_matrix(
    df: pd.DataFrame,
    feature_set: str,
    age_align_ref: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Extract feature matrix, encode PTGENDER, and optionally align AGE mean (unsupervised)."""
    cols = get_feature_columns(df, feature_set)
    X = df[cols].copy()
    if "PTGENDER" in X.columns:
        X["PTGENDER"] = X["PTGENDER"].map({"Male": 1.0, "Female": 0.0}).astype(float)
    if age_align_ref is not None and "AGE" in X.columns and "AGE" in age_align_ref.columns:
        X["AGE"] = X["AGE"] - (X["AGE"].mean() - age_align_ref["AGE"].mean())
    return X
