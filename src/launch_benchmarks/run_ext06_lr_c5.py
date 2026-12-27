"""Evaluate Baseline_LR_C5 on 05 -> 06 (20 C5 features, 5-fold Stratified CV, AGE aligned)."""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.configs.dataset_configs import RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import tune_oof_multipliers


def run_ext06_lr_c5(n_splits: int = 5, seed: int = SEED) -> pd.DataFrame:
    df5 = load_dataset("05")
    df6 = load_dataset("06")
    y5, _ = encode_labels(df5)
    y6, _ = encode_labels(df6)

    X5 = build_feature_matrix(df5, "C5")
    X6 = build_feature_matrix(df6, "C5", age_align_ref=df5)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_p = np.zeros((len(y5), 3), dtype=np.float64)
    ext_p = np.zeros((len(y6), 3), dtype=np.float64)

    for tr, va in cv.split(X5, y5):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)),
        ])
        pipe.fit(X5.iloc[tr], y5[tr])
        oof_p[va] = pipe.predict_proba(X5.iloc[va])
        ext_p += pipe.predict_proba(X6) / n_splits

    w, _ = tune_oof_multipliers(oof_p, y5, n_restarts=20, seed=seed)

    rows = []
    for dom, y_t, p in [("Internal_OOF", y5, oof_p), ("External_06", y6, ext_p)]:
        m_def = compute_classification_metrics(y_t, p)
        rows.append({"Model": "Baseline_LR_C5", "Variant": "Default", "Domain": dom, **m_def})
        m_oof = compute_classification_metrics(y_t, p, weights=w)
        rows.append({"Model": "Baseline_LR_C5", "Variant": "OOF-Tuned", "Domain": dom, **m_oof})

    out_df = pd.DataFrame(rows)
    out_dir = RESULTS_DIR / "part4_ext06_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "part4_ext06_baseline_lr_c5.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
    print(out_df[["Model", "Variant", "Domain", "Macro_F1", "MAUC", "BCA", "Severe_AD_CN"]].round(4).to_string(index=False))
    return out_df


if __name__ == "__main__":
    run_ext06_lr_c5()
