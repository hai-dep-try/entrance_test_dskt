"""Dataset loading and deterministic SYNTH_ID splitting."""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from src.configs.dataset_configs import CLASS_NAMES, DATA_DIR, DATASET_FILES, SEED


def load_dataset(key: str) -> pd.DataFrame:
    """Load one of the 7 benchmark CSV tables by short key ('01'..'06', '03b')."""
    if key not in DATASET_FILES:
        raise KeyError(f"Unknown dataset key '{key}'. Valid keys: {list(DATASET_FILES)}")
    path = DATA_DIR / DATASET_FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path)


def encode_labels(df: pd.DataFrame) -> Tuple[np.ndarray, LabelEncoder]:
    """Encode DX into ['AD', 'CN', 'MCI'] -> [0, 1, 2]."""
    le = LabelEncoder()
    le.fit(CLASS_NAMES)
    return le.transform(df["DX"]), le


def get_dev_test_split(
    df_ref: pd.DataFrame | None = None,
    test_size: float = 0.2,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic stratified (dev_ids, test_ids, y_dev, y_test) matching report.md."""
    if df_ref is None:
        df_ref = load_dataset("01")
    y_all, _ = encode_labels(df_ref)
    dev_ids, test_ids, y_dev, y_test = train_test_split(
        df_ref["SYNTH_ID"].to_numpy(),
        y_all,
        test_size=test_size,
        stratify=y_all,
        random_state=seed,
    )
    assert len(set(dev_ids) & set(test_ids)) == 0, "Data leakage between dev and test IDs!"
    return dev_ids, test_ids, y_dev, y_test


def build_splits_table(seed: int = SEED) -> pd.DataFrame:
    """Create full SYNTH_ID split table with dev/test, 5-fold CV, and 10-fold CV assignments."""
    df_01 = load_dataset("01")
    dev_ids, test_ids, y_dev, _ = get_dev_test_split(df_01, seed=seed)

    cv5_map = {}
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_idx, (_, va_idx) in enumerate(skf5.split(dev_ids, y_dev), start=1):
        for i in va_idx:
            cv5_map[dev_ids[i]] = fold_idx

    cv10_map = {}
    skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    for fold_idx, (_, va_idx) in enumerate(skf10.split(dev_ids, y_dev), start=1):
        for i in va_idx:
            cv10_map[dev_ids[i]] = fold_idx

    test_set = set(test_ids)
    rows = []
    for synth_id, dx in zip(df_01["SYNTH_ID"], df_01["DX"]):
        split = "test" if synth_id in test_set else "dev"
        rows.append(
            {
                "SYNTH_ID": synth_id,
                "DX": dx,
                "split": split,
                "cv5_fold": cv5_map.get(synth_id, 0),
                "cv10_fold": cv10_map.get(synth_id, 0),
            }
        )
    return pd.DataFrame(rows)
