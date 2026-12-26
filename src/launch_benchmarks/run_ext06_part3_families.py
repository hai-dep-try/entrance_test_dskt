"""Evaluate remaining Part 3 model families on 05 -> 06 (All27, 5-fold Stratified CV)."""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.configs.dataset_configs import RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import tune_oof_multipliers


def run_ext06_part3_families(n_splits: int = 5, seed: int = SEED) -> pd.DataFrame:
    df5 = load_dataset("05")
    df6 = load_dataset("06")
    y5, _ = encode_labels(df5)
    y6, _ = encode_labels(df6)

    X5 = build_feature_matrix(df5, "All27")
    X6 = build_feature_matrix(df6, "All27", age_align_ref=df5)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(cv.split(X5, y5))

    specs = {
        "Poly2_LogReg_All27": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("lr", LogisticRegression(C=0.01, class_weight="balanced", solver="lbfgs", max_iter=1500, random_state=seed)),
        ]),
        "QDA_Reg03_All27": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("qda", QuadraticDiscriminantAnalysis(reg_param=0.3)),
        ]),
        "MLP_All27": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1, early_stopping=True, max_iter=500, random_state=seed)),
        ]),
        "ET_All27": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("et", ExtraTreesClassifier(n_estimators=300, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=-1)),
        ]),
        "LGBM_All27": lambda: lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.03, max_depth=3, num_leaves=15,
            reg_lambda=1.0, min_child_samples=20, class_weight="balanced",
            random_state=seed, verbose=-1, n_jobs=-1,
        ),
    }

    rows = []
    for name, builder in specs.items():
        oof_p = np.zeros((len(y5), 3), dtype=np.float64)
        ext_p = np.zeros((len(y6), 3), dtype=np.float64)
        for tr, va in splits:
            model = builder()
            model.fit(X5.iloc[tr], y5[tr])
            oof_p[va] = model.predict_proba(X5.iloc[va])
            ext_p += model.predict_proba(X6) / n_splits

        w, _ = tune_oof_multipliers(oof_p, y5, n_restarts=20, seed=seed)
        for dom, y_t, p in [("Internal_OOF", y5, oof_p), ("External_06", y6, ext_p)]:
            m_def = compute_classification_metrics(y_t, p)
            rows.append({"Model": name, "Variant": "Default", "Domain": dom, **m_def})
            m_oof = compute_classification_metrics(y_t, p, weights=w)
            rows.append({"Model": name, "Variant": "OOF-Tuned", "Domain": dom, **m_oof})

    out_df = pd.DataFrame(rows)
    out_dir = RESULTS_DIR / "part4_ext06_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "part4_ext06_part3_families_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
    print(out_df[["Model", "Variant", "Domain", "Macro_F1", "MAUC", "BCA", "Severe_AD_CN"]].to_string(index=False))
    return out_df


if __name__ == "__main__":
    run_ext06_part3_families()
