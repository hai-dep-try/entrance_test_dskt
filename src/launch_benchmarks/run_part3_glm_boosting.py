"""Quick benchmark: GLM + Residual Boosting (CatBoost, LightGBM, XGBoost) on Part 3.3 (01_mri_summary_dx, C1, 5-fold)."""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import xgboost as xgb

from src.configs.dataset_configs import CLASS_NAMES, RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import get_dev_test_split, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import tune_oof_multipliers


def make_glm(seed: int) -> Pipeline:
    return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))])


def inner_oof_logits(X_tr: pd.DataFrame, y_tr: np.ndarray, seed: int) -> np.ndarray:
    icv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = np.zeros((len(y_tr), 3), dtype=np.float64)
    for itr, iva in icv.split(X_tr, y_tr):
        m = make_glm(seed)
        m.fit(X_tr.iloc[itr], y_tr[itr])
        out[iva] = m.decision_function(X_tr.iloc[iva])
    return out


def main():
    df01 = load_dataset("01")
    dev_ids, test_ids, y_dev, y_test = get_dev_test_split(df01, seed=SEED)
    df_idx = df01.set_index("SYNTH_ID")
    X_dev = build_feature_matrix(df_idx.loc[dev_ids].reset_index(), "C1")
    X_test = build_feature_matrix(df_idx.loc[test_ids].reset_index(), "C1")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = {k: np.zeros((len(y_dev), 3)) for k in ["GLM", "GLM+CB", "GLM+LGB", "GLM+XGB"]}
    test = {k: np.zeros((len(y_test), 3)) for k in oof}
    fold_f1_glm = []

    for fold_idx, (tr, va) in enumerate(cv.split(X_dev, y_dev), 1):
        X_tr, y_tr = X_dev.iloc[tr], y_dev[tr]
        X_va, y_va = X_dev.iloc[va], y_dev[va]

        l_tr = inner_oof_logits(X_tr, y_tr, SEED)
        glm = make_glm(SEED)
        glm.fit(X_tr, y_tr)
        l_va = glm.decision_function(X_va)
        l_te = glm.decision_function(X_test)

        oof["GLM"][va] = glm.predict_proba(X_va)
        test["GLM"] += glm.predict_proba(X_test) / 5.0
        fold_f1_glm.append(f1_score(y_va, np.argmax(oof["GLM"][va], axis=1), average="macro"))

        # CatBoost
        p_tr, p_va, p_te = Pool(X_tr, y_tr, baseline=l_tr), Pool(X_va, y_va, baseline=l_va), Pool(X_test, baseline=l_te)
        cb = CatBoostClassifier(
            iterations=500, learning_rate=0.02, depth=3, l2_leaf_reg=15.0,
            random_seed=SEED, verbose=0, allow_writing_files=False
        )
        cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=50, verbose=False)
        oof["GLM+CB"][va] = cb.predict_proba(p_va)
        test["GLM+CB"] += cb.predict_proba(p_te) / 5.0

        # LightGBM
        dtr = lgb.Dataset(X_tr, label=y_tr, init_score=l_tr.ravel(order="F"))
        dva = lgb.Dataset(X_va, label=y_va, init_score=l_va.ravel(order="F"), reference=dtr)
        bst = lgb.train(
            {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
             "learning_rate": 0.02, "max_depth": 3, "num_leaves": 7,
             "min_child_samples": 25, "reg_lambda": 15.0, "seed": SEED, "n_jobs": 4, "verbose": -1},
            dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        oof["GLM+LGB"][va] = softmax(l_va + bst.predict(X_va, raw_score=True), axis=1)
        test["GLM+LGB"] += softmax(l_te + bst.predict(X_test, raw_score=True), axis=1) / 5.0

        # XGBoost
        dx_tr = xgb.DMatrix(X_tr, label=y_tr, base_margin=l_tr)
        dx_va = xgb.DMatrix(X_va, label=y_va, base_margin=l_va)
        dx_te = xgb.DMatrix(X_test, base_margin=l_te)
        xb = xgb.train(
            {"objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
             "eta": 0.02, "max_depth": 3, "reg_lambda": 15.0, "min_child_weight": 5,
             "seed": SEED, "nthread": 4},
            dx_tr, num_boost_round=500, evals=[(dx_va, "val")], early_stopping_rounds=50, verbose_eval=False
        )
        oof["GLM+XGB"][va] = xb.predict(dx_va)
        test["GLM+XGB"] += xb.predict(dx_te) / 5.0

    print("GLM fold Macro-F1:", [round(x, 4) for x in fold_f1_glm], f"mean={np.mean(fold_f1_glm):.4f} std={np.std(fold_f1_glm):.4f}")

    rows = []
    for name in ["GLM", "GLM+CB", "GLM+LGB", "GLM+XGB"]:
        w, _ = tune_oof_multipliers(oof[name], y_dev, n_restarts=15, seed=SEED)
        for variant, wt in [("Default", None), ("OOF-Tuned", w)]:
            mo = compute_classification_metrics(y_dev, oof[name], weights=wt)
            mt = compute_classification_metrics(y_test, test[name], weights=wt)
            rows.append({
                "Model": name, "Variant": variant,
                "CV_OOF_F1": mo["Macro_F1"], "CV_OOF_MAUC": mo["MAUC"],
                "Test_F1": mt["Macro_F1"], "Test_MAUC": mt["MAUC"],
                "Test_BCA": mt["BCA"], "Test_Acc": mt["Accuracy"],
                "Severe_AD_CN": mt["Severe_AD_CN"],
            })

    df_res = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "benchmarks" / "part3_glm_boosting_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
