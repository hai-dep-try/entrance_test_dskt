"""Run C1-C5 ablation on dev/test split for Baseline LR, Spline_LogReg, GLM+XGB, and MLP_Local."""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.configs.dataset_configs import RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import tune_oof_multipliers

CONFIG_SPECS = [
    ("C1", "01", "C1"),
    ("C2a", "03", "C2a"),
    ("C2b", "03b", "C2b"),
    ("C3", "04", "C3"),
    ("C4", "04", "C4"),
    ("C5", "05", "C5"),
]


def _fit_eval_pipeline(builder, X_dev, y_dev, X_test, y_test, splits, seed=SEED):
    oof_p = np.zeros((len(y_dev), 3), dtype=np.float64)
    tst_p = np.zeros((len(y_test), 3), dtype=np.float64)
    for tr, va in splits:
        model = builder()
        model.fit(X_dev.iloc[tr], y_dev[tr])
        oof_p[va] = model.predict_proba(X_dev.iloc[va])
        tst_p += model.predict_proba(X_test) / len(splits)
    w, _ = tune_oof_multipliers(oof_p, y_dev, n_restarts=15, seed=seed)
    return oof_p, tst_p, w


def _fit_eval_glm_xgb(X_dev, y_dev, X_test, y_test, splits, high_dim=False, seed=SEED):
    oof_p = np.zeros((len(y_dev), 3), dtype=np.float64)
    tst_p = np.zeros((len(y_test), 3), dtype=np.float64)
    colsample = 0.5 if high_dim else 1.0
    for tr, va in splits:
        imp = SimpleImputer(strategy="median", add_indicator=True)
        sc = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(X_dev.iloc[tr]))
        Xva = sc.transform(imp.transform(X_dev.iloc[va]))
        Xte = sc.transform(imp.transform(X_test))

        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        l_tr = np.zeros((len(tr), 3), dtype=np.float64)
        for itr, iva in inner.split(Xtr, y_dev[tr]):
            g = LogisticRegression(C=1.0, max_iter=1500, random_state=seed).fit(Xtr[itr], y_dev[tr][itr])
            l_tr[iva] = g.decision_function(Xtr[iva])
        g_full = LogisticRegression(C=1.0, max_iter=1500, random_state=seed).fit(Xtr, y_dev[tr])
        l_va = g_full.decision_function(Xva)
        l_te = g_full.decision_function(Xte)

        dtr = xgb.DMatrix(Xtr, label=y_dev[tr], base_margin=l_tr.ravel())
        dva = xgb.DMatrix(Xva, label=y_dev[va], base_margin=l_va.ravel())
        dte = xgb.DMatrix(Xte, base_margin=l_te.ravel())
        params = {
            "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
            "max_depth": 3, "eta": 0.02, "reg_lambda": 15.0,
            "colsample_bytree": colsample, "nthread": -1,
            "seed": seed, "verbosity": 0,
        }
        bst = xgb.train(params, dtr, num_boost_round=400, evals=[(dva, "v")],
                        early_stopping_rounds=40, verbose_eval=False)
        oof_p[va] = bst.predict(dva)
        tst_p += bst.predict(dte) / len(splits)

    w, _ = tune_oof_multipliers(oof_p, y_dev, n_restarts=15, seed=seed)
    return oof_p, tst_p, w


def run_ablation(seed: int = SEED) -> pd.DataFrame:
    splits_df = pd.read_csv(RESULTS_DIR / "splits/synth_id_splits.csv")
    dev_ids = set(splits_df.loc[splits_df["split"] == "dev", "SYNTH_ID"])
    test_ids = set(splits_df.loc[splits_df["split"] == "test", "SYNTH_ID"])

    rows = []
    for cfg_name, table_key, fset in CONFIG_SPECS:
        df = load_dataset(table_key)
        dev = df[df["SYNTH_ID"].isin(dev_ids)].sort_values("SYNTH_ID").reset_index(drop=True)
        test = df[df["SYNTH_ID"].isin(test_ids)].sort_values("SYNTH_ID").reset_index(drop=True)
        y_dev, _ = encode_labels(dev)
        y_test, _ = encode_labels(test)
        X_dev = build_feature_matrix(dev, fset)
        X_test = build_feature_matrix(test, fset)
        n_feat = X_dev.shape[1]

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(cv.split(X_dev, y_dev))

        is_high = n_feat > 100
        spline_C = 0.05 if is_high else 0.5

        models = {
            "Baseline_LR": lambda: Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)),
            ]),
            "Spline_LogReg": lambda: Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", StandardScaler()),
                ("sp", SplineTransformer(n_knots=3, degree=3)),
                ("lr", LogisticRegression(C=spline_C, max_iter=2000, random_state=seed)),
            ]),
            "MLP_Local": lambda: Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1, early_stopping=True, max_iter=500, random_state=seed)),
            ]),
        }

        print(f"=== {cfg_name} ({table_key}, {n_feat} features) ===", flush=True)
        for mname, builder in models.items():
            oof_p, tst_p, w = _fit_eval_pipeline(builder, X_dev, y_dev, X_test, y_test, splits, seed)
            m_def = compute_classification_metrics(y_test, tst_p)
            m_oof = compute_classification_metrics(y_test, tst_p, weights=w)
            rows.append({"Config": cfg_name, "Features": n_feat, "Model": mname, "Variant": "Default", **m_def})
            rows.append({"Config": cfg_name, "Features": n_feat, "Model": mname, "Variant": "OOF-Tuned", **m_oof})
            print(f"  {mname:14s} | Def F1={m_def['Macro_F1']:.4f} | OOF-Tuned F1={m_oof['Macro_F1']:.4f} MAUC={m_oof['MAUC']:.4f} BCA={m_oof['BCA']:.4f} ADCN={m_oof['Severe_AD_CN']}", flush=True)

        oof_g, tst_g, w_g = _fit_eval_glm_xgb(X_dev, y_dev, X_test, y_test, splits, high_dim=is_high, seed=seed)
        mg_def = compute_classification_metrics(y_test, tst_g)
        mg_oof = compute_classification_metrics(y_test, tst_g, weights=w_g)
        rows.append({"Config": cfg_name, "Features": n_feat, "Model": "GLM+XGB", "Variant": "Default", **mg_def})
        rows.append({"Config": cfg_name, "Features": n_feat, "Model": "GLM+XGB", "Variant": "OOF-Tuned", **mg_oof})
        print(f"  {'GLM+XGB':14s} | Def F1={mg_def['Macro_F1']:.4f} | OOF-Tuned F1={mg_oof['Macro_F1']:.4f} MAUC={mg_oof['MAUC']:.4f} BCA={mg_oof['BCA']:.4f} ADCN={mg_oof['Severe_AD_CN']}", flush=True)

    out_df = pd.DataFrame(rows)
    out_dir = RESULTS_DIR / "part4_charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "part4_ablation_6families_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")
    return out_df


if __name__ == "__main__":
    run_ablation()
