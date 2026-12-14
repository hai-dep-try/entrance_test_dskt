"""Dataset paths, feature definitions, and reproducibility constants."""

import os
from pathlib import Path

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_dir() -> Path:
    """Resolve data directory supporting both data/ and data/entrance_test/."""
    env_dir = os.environ.get("ENTRANCE_TEST_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    for candidate in (PROJECT_ROOT / "data", PROJECT_ROOT / "data" / "entrance_test"):
        if (candidate / "01_mri_summary_dx.csv").exists():
            return candidate
    return PROJECT_ROOT / "data"


DATA_DIR = resolve_data_dir()
RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = RESULTS_DIR / "splits"
BENCHMARKS_DIR = RESULTS_DIR / "benchmarks"

DATASET_FILES = {
    "01": "01_mri_summary_dx.csv",
    "02": "02_mri_summary_mmse.csv",
    "03": "03_cortical_thickness_reduced.csv",
    "03b": "03b_cortical_thickness_full.csv",
    "04": "04_multimodal_complete.csv",
    "05": "05_multimodal_missing.csv",
    "06": "06_external_hospital.csv",
}

ID_COLS = ["SYNTH_ID", "SYNTH_COHORT"]
TARGET_COLS = ["DX", "DX_AD_CN", "MMSE"]
CLASS_NAMES = ["AD", "CN", "MCI"]

C1_FEATURES = [
    "AGE",
    "PTGENDER",
    "PTEDUCAT",
    "Ventricles_ICV_ratio",
    "Hippocampus_ICV_ratio",
    "WholeBrain_ICV_ratio",
    "Entorhinal_ICV_ratio",
    "Fusiform_ICV_ratio",
    "MidTemp_ICV_ratio",
]

DEFAULT_NET_FEATURES = [
    "APOE4",
    "LH_Default_mean",
    "RH_Default_mean",
    "Bilateral_Default_mean",
    "Default_asymmetry",
    "Default_combined_mean",
]

BIO_COLS = ["ABETA", "TAU", "PTAU", "AMYLOID_PET", "FDG"]

C3_FEATURES = C1_FEATURES + DEFAULT_NET_FEATURES
BASE_FEATURES = C3_FEATURES + BIO_COLS  # 20 multimodal features (C4 / C5)

RAW_VOL_FEATURES = [
    "Ventricles",
    "Hippocampus",
    "WholeBrain",
    "Entorhinal",
    "Fusiform",
    "MidTemp",
    "ICV",
]

ALL27_FEATURES = BASE_FEATURES + RAW_VOL_FEATURES
