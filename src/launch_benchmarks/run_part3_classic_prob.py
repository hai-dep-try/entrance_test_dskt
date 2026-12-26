"""Classic probabilistic/statistical medical models on Part 3.3 (01_mri_summary_dx, C1, 5-fold)."""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from src.configs.dataset_configs import RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import get_dev_test_split, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import tune_oof_multipliers


def get_models(seed: int):
    return {
        "GaussianNB": Pipeline([("sc", StandardScaler()), ("clf", GaussianNB())]),
        "LDA": Pipeline([("sc", StandardScaler()), ("clf", LinearDiscriminantAnalysis())]),
        "LDA_Shrinkage": Pipeline(
            [("sc", StandardScaler()), ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]
        ),
        "QDA": Pipeline([("sc", StandardScaler()), ("clf", QuadraticDiscriminantAnalysis(reg_param=0.1))]),
        "QDA_Reg03": Pipeline([("sc", StandardScaler()), ("clf", QuadraticDiscriminantAnalysis(reg_param=0.3))]),
        "Spline_LogReg": Pipeline(
            [
                ("sc", StandardScaler()),
                ("spl", SplineTransformer(n_knots=3, degree=3)),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
            ]
        ),
        "Poly2_LogReg": Pipeline(
            [
                ("sc", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("sc2", StandardScaler()),
                ("clf", LogisticRegression(C=0.01, max_iter=1000, random_state=seed)),
            ]
        ),
    }


def main():
    df01 = load_dataset("01")
    dev_ids, test_ids, y_dev, y_test = get_dev_test_split(df01, seed=SEED)
    df_idx = df01.set_index("SYNTH_ID")
    X_dev = build_feature_matrix(df_idx.loc[dev_ids].reset_index(), "C1")
    X_test = build_feature_matrix(df_idx.loc[test_ids].reset_index(), "C1")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = get_models(SEED)

    rows = []
    for name, _ in models.items():
        oof_p = np.zeros((len(y_dev), 3), dtype=np.float64)
        for tr, va in cv.split(X_dev, y_dev):
            m = get_models(SEED)[name]
            m.fit(X_dev.iloc[tr], y_dev[tr])
            oof_p[va] = m.predict_proba(X_dev.iloc[va])

        full_m = get_models(SEED)[name]
        full_m.fit(X_dev, y_dev)
        test_p = full_m.predict_proba(X_test)

        w, _ = tune_oof_multipliers(oof_p, y_dev, n_restarts=15, seed=SEED)
        for variant, wt in [("Default", None), ("OOF-Tuned", w)]:
            mo = compute_classification_metrics(y_dev, oof_p, weights=wt)
            mt = compute_classification_metrics(y_test, test_p, weights=wt)
            rows.append(
                {
                    "Model": name,
                    "Variant": variant,
                    "CV_OOF_F1": mo["Macro_F1"],
                    "CV_OOF_MAUC": mo["MAUC"],
                    "Test_F1": mt["Macro_F1"],
                    "Test_MAUC": mt["MAUC"],
                    "Test_BCA": mt["BCA"],
                    "Test_Acc": mt["Accuracy"],
                    "Test_LogLoss": mt["LogLoss"],
                    "Severe_AD_CN": mt["Severe_AD_CN"],
                }
            )

    df_res = pd.DataFrame(rows).sort_values(["Variant", "Test_F1"], ascending=[False, False])
    out_path = RESULTS_DIR / "benchmarks" / "part3_classic_prob_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
