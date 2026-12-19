"""5-fold Optuna-tuned GLM + Residual Boosting (CatBoost, LightGBM, XGBoost) on 05 -> 06."""

import warnings
warnings.filterwarnings("ignore")

import json
import time
import numpy as np
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import pandas as pd
from scipy.special import softmax
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import xgboost as xgb

from src.configs.dataset_configs import RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import tune_oof_multipliers


def _make_glm(imputer_kind: str, C: float, l1_ratio: float, seed: int) -> Pipeline:
    if imputer_kind == "iterative":
        imp = IterativeImputer(
            estimator=BayesianRidge(), max_iter=15, random_state=seed, add_indicator=False
        )
    else:
        imp = SimpleImputer(strategy="median", add_indicator=False)

    if l1_ratio > 0.0:
        lr = LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=1500, random_state=seed)
    else:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000, random_state=seed)

    return Pipeline([("imp", imp), ("sc", StandardScaler()), ("lr", lr)])


def _compute_inner_oof_logits(
    X_tr: pd.DataFrame, y_tr: np.ndarray, imputer_kind: str, C: float, l1_ratio: float, seed: int
) -> np.ndarray:
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    logits_tr = np.zeros((len(y_tr), 3), dtype=np.float64)
    for itr, iva in inner_cv.split(X_tr, y_tr):
        glm = _make_glm(imputer_kind, C, l1_ratio, seed)
        glm.fit(X_tr.iloc[itr], y_tr[itr])
        logits_tr[iva] = glm.decision_function(X_tr.iloc[iva])
    return logits_tr


def run_glm_boosting_optuna(
    n_splits: int = 5,
    n_glm_trials: int = 20,
    n_tree_trials: int = 25,
    seed: int = SEED,
) -> pd.DataFrame:
    t0 = time.time()
    df5 = load_dataset("05")
    df6 = load_dataset("06")
    y5, _ = encode_labels(df5)
    y6, _ = encode_labels(df6)

    X5 = build_feature_matrix(df5, "All27")
    X6 = build_feature_matrix(df6, "All27", age_align_ref=df5)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(cv.split(X5, y5))

    # Stage 1: Optuna tune GLM (5-fold OOF LogLoss)
    def glm_objective(trial):
        imp_kind = trial.suggest_categorical("imputer", ["iterative", "median"])
        C = trial.suggest_float("C", 0.01, 2.0, log=True)
        l1_ratio = trial.suggest_float("l1_ratio", 0.0, 0.5)
        oof = np.zeros((len(y5), 3), dtype=np.float64)
        for tr, va in splits:
            glm = _make_glm(imp_kind, C, l1_ratio, seed)
            glm.fit(X5.iloc[tr], y5[tr])
            oof[va] = glm.predict_proba(X5.iloc[va])
        return log_loss(y5, oof, labels=[0, 1, 2])

    glm_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    glm_study.optimize(glm_objective, n_trials=n_glm_trials)
    best_glm = glm_study.best_params
    print(f"[Stage 1] Best GLM OOF LogLoss={glm_study.best_value:.4f} | params={best_glm}", flush=True)

    # Precompute leak-free GLM logits once for Stage 2
    fold_logits = []
    oof_glm = np.zeros((len(y5), 3), dtype=np.float64)
    ext_glm = np.zeros((len(y6), 3), dtype=np.float64)
    for tr, va in splits:
        X_tr, y_tr = X5.iloc[tr], y5[tr]
        X_va = X5.iloc[va]
        l_tr = _compute_inner_oof_logits(
            X_tr, y_tr, best_glm["imputer"], best_glm["C"], best_glm["l1_ratio"], seed
        )
        glm_full = _make_glm(best_glm["imputer"], best_glm["C"], best_glm["l1_ratio"], seed)
        glm_full.fit(X_tr, y_tr)
        l_va = glm_full.decision_function(X_va)
        l_ex = glm_full.decision_function(X6)
        fold_logits.append((l_tr, l_va, l_ex))
        oof_glm[va] = glm_full.predict_proba(X_va)
        ext_glm += glm_full.predict_proba(X6) / n_splits

    # Stage 2a: Optuna tune CatBoost residual trees
    def run_cb_params(params, return_ext=False):
        alpha = params["alpha"]
        oof = np.zeros((len(y5), 3), dtype=np.float64)
        ext = np.zeros((len(y6), 3), dtype=np.float64)
        for (tr, va), (l_tr, l_va, l_ex) in zip(splits, fold_logits):
            pool_tr = Pool(X5.iloc[tr], y5[tr], baseline=alpha * l_tr)
            pool_va = Pool(X5.iloc[va], y5[va], baseline=alpha * l_va)
            cb = CatBoostClassifier(
                iterations=800,
                learning_rate=params["learning_rate"],
                depth=params["depth"],
                l2_leaf_reg=params["l2_leaf_reg"],
                rsm=params["rsm"],
                random_strength=params["random_strength"],
                random_seed=seed,
                verbose=0,
                allow_writing_files=False,
            )
            cb.fit(pool_tr, eval_set=pool_va, early_stopping_rounds=50, verbose=False)
            oof[va] = cb.predict_proba(pool_va)
            if return_ext:
                ext += cb.predict_proba(Pool(X6, baseline=alpha * l_ex)) / n_splits
        return (oof, ext) if return_ext else log_loss(y5, oof, labels=[0, 1, 2])

    cb_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    cb_study.optimize(
        lambda tr: run_cb_params(
            {
                "alpha": tr.suggest_float("alpha", 0.5, 1.0),
                "depth": tr.suggest_int("depth", 2, 4),
                "learning_rate": tr.suggest_float("learning_rate", 0.01, 0.05, log=True),
                "l2_leaf_reg": tr.suggest_float("l2_leaf_reg", 5.0, 40.0, log=True),
                "rsm": tr.suggest_float("rsm", 0.5, 1.0),
                "random_strength": tr.suggest_float("random_strength", 0.5, 5.0),
            }
        ),
        n_trials=n_tree_trials,
    )
    oof_cb, ext_cb = run_cb_params(cb_study.best_params, return_ext=True)
    print(f"[Stage 2a] Best GLM+CatBoost OOF LogLoss={cb_study.best_value:.4f}", flush=True)

    # Stage 2b: Optuna tune LightGBM residual trees
    def run_lgb_params(params, return_ext=False):
        alpha = params["alpha"]
        oof = np.zeros((len(y5), 3), dtype=np.float64)
        ext = np.zeros((len(y6), 3), dtype=np.float64)
        for (tr, va), (l_tr, l_va, l_ex) in zip(splits, fold_logits):
            dtr = lgb.Dataset(X5.iloc[tr], label=y5[tr], init_score=(alpha * l_tr).ravel(order="F"))
            dva = lgb.Dataset(X5.iloc[va], label=y5[va], init_score=(alpha * l_va).ravel(order="F"), reference=dtr)
            lgb_p = {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "learning_rate": params["learning_rate"],
                "max_depth": params["max_depth"],
                "num_leaves": params["num_leaves"],
                "min_child_samples": params["min_child_samples"],
                "subsample": params["subsample"],
                "subsample_freq": 1,
                "colsample_bytree": params["colsample_bytree"],
                "reg_lambda": params["reg_lambda"],
                "reg_alpha": params["reg_alpha"],
                "seed": seed,
                "n_jobs": 4,
                "verbose": -1,
            }
            bst = lgb.train(
                lgb_p, dtr, num_boost_round=800, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)]
            )
            oof[va] = softmax(alpha * l_va + bst.predict(X5.iloc[va], raw_score=True), axis=1)
            if return_ext:
                ext += softmax(alpha * l_ex + bst.predict(X6, raw_score=True), axis=1) / n_splits
        return (oof, ext) if return_ext else log_loss(y5, oof, labels=[0, 1, 2])

    lgb_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    lgb_study.optimize(
        lambda tr: run_lgb_params(
            {
                "alpha": tr.suggest_float("alpha", 0.5, 1.0),
                "max_depth": tr.suggest_int("max_depth", 2, 4),
                "num_leaves": tr.suggest_int("num_leaves", 4, 15),
                "learning_rate": tr.suggest_float("learning_rate", 0.01, 0.05, log=True),
                "reg_lambda": tr.suggest_float("reg_lambda", 5.0, 40.0, log=True),
                "reg_alpha": tr.suggest_float("reg_alpha", 0.0, 5.0),
                "min_child_samples": tr.suggest_int("min_child_samples", 15, 50),
                "colsample_bytree": tr.suggest_float("colsample_bytree", 0.5, 1.0),
                "subsample": tr.suggest_float("subsample", 0.6, 1.0),
            }
        ),
        n_trials=n_tree_trials,
    )
    oof_lgb, ext_lgb = run_lgb_params(lgb_study.best_params, return_ext=True)
    print(f"[Stage 2b] Best GLM+LightGBM OOF LogLoss={lgb_study.best_value:.4f}", flush=True)

    # Stage 2c: Optuna tune XGBoost residual trees
    def run_xgb_params(params, return_ext=False):
        alpha = params["alpha"]
        oof = np.zeros((len(y5), 3), dtype=np.float64)
        ext = np.zeros((len(y6), 3), dtype=np.float64)
        for (tr, va), (l_tr, l_va, l_ex) in zip(splits, fold_logits):
            dtr = xgb.DMatrix(X5.iloc[tr], label=y5[tr], base_margin=alpha * l_tr)
            dva = xgb.DMatrix(X5.iloc[va], label=y5[va], base_margin=alpha * l_va)
            xgb_p = {
                "objective": "multi:softprob",
                "num_class": 3,
                "eval_metric": "mlogloss",
                "eta": params["eta"],
                "max_depth": params["max_depth"],
                "subsample": params["subsample"],
                "colsample_bytree": params["colsample_bytree"],
                "reg_lambda": params["reg_lambda"],
                "reg_alpha": params["reg_alpha"],
                "min_child_weight": params["min_child_weight"],
                "seed": seed,
                "nthread": 4,
            }
            bst = xgb.train(
                xgb_p, dtr, num_boost_round=800, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False
            )
            oof[va] = bst.predict(dva)
            if return_ext:
                ext += bst.predict(xgb.DMatrix(X6, base_margin=alpha * l_ex)) / n_splits
        return (oof, ext) if return_ext else log_loss(y5, oof, labels=[0, 1, 2])

    xgb_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    xgb_study.optimize(
        lambda tr: run_xgb_params(
            {
                "alpha": tr.suggest_float("alpha", 0.5, 1.0),
                "max_depth": tr.suggest_int("max_depth", 2, 4),
                "eta": tr.suggest_float("eta", 0.01, 0.05, log=True),
                "reg_lambda": tr.suggest_float("reg_lambda", 5.0, 40.0, log=True),
                "reg_alpha": tr.suggest_float("reg_alpha", 0.0, 5.0),
                "min_child_weight": tr.suggest_float("min_child_weight", 2.0, 15.0),
                "colsample_bytree": tr.suggest_float("colsample_bytree", 0.5, 1.0),
                "subsample": tr.suggest_float("subsample", 0.6, 1.0),
            }
        ),
        n_trials=n_tree_trials,
    )
    oof_xgb, ext_xgb = run_xgb_params(xgb_study.best_params, return_ext=True)
    print(f"[Stage 2c] Best GLM+XGBoost OOF LogLoss={xgb_study.best_value:.4f}", flush=True)

    blend_oof = (oof_cb + oof_lgb + oof_xgb) / 3.0
    blend_ext = (ext_cb + ext_lgb + ext_xgb) / 3.0

    candidates = [
        ("GLM_Optuna", oof_glm, ext_glm),
        ("GLM+CatBoost_Optuna", oof_cb, ext_cb),
        ("GLM+LightGBM_Optuna", oof_lgb, ext_lgb),
        ("GLM+XGBoost_Optuna", oof_xgb, ext_xgb),
        ("Blend_3_GLM_Boost_Optuna", blend_oof, blend_ext),
    ]

    tp_dir = RESULTS_DIR / "part4_tabpfn_thinking_outputs"
    tp_oof_path = tp_dir / "tabpfn_thinking_oof_preds_All27_max.csv"
    tp_ext_path = tp_dir / "tabpfn_thinking_ext06_preds_All27_max.csv"
    if tp_oof_path.exists() and tp_ext_path.exists():
        tp_oof = pd.read_csv(tp_oof_path)[["prob_AD", "prob_CN", "prob_MCI"]].to_numpy()
        tp_ext = pd.read_csv(tp_ext_path)[["prob_AD", "prob_CN", "prob_MCI"]].to_numpy()
        for w_tp in [0.5, 0.6, 0.7]:
            candidates.append(
                (
                    f"Blend_GLMBoostOpt+TabPFN({w_tp:.1f})",
                    w_tp * tp_oof + (1.0 - w_tp) * blend_oof,
                    w_tp * tp_ext + (1.0 - w_tp) * blend_ext,
                )
            )

    rows = []
    for name, oof_p, ext_p in candidates:
        w, _ = tune_oof_multipliers(oof_p, y5, n_restarts=20, seed=seed)
        for dom, y_t, p in [("Internal_OOF", y5, oof_p), ("External_06", y6, ext_p)]:
            m = compute_classification_metrics(y_t, p, weights=w)
            rows.append({"Model": name, "Domain": dom, **m})

    summary_df = pd.DataFrame(rows)
    out_dir = RESULTS_DIR / "part4_ext06_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "part4_ext06_glm_boosting_summary.csv", index=False)

    best_params = {
        "n_splits": n_splits,
        "glm": best_glm,
        "catboost": cb_study.best_params,
        "lightgbm": lgb_study.best_params,
        "xgboost": xgb_study.best_params,
    }
    (out_dir / "glm_boosting_best_params.json").write_text(
        json.dumps(best_params, indent=2), encoding="utf-8"
    )

    print(f"\nDone in {time.time() - t0:.1f}s -> {out_dir / 'part4_ext06_glm_boosting_summary.csv'}")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    run_glm_boosting_optuna()
