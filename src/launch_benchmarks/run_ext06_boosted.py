"""Reproducible extended pipeline: 05_multimodal_missing -> 06_external_hospital (All27 + Stacking)."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.model_selection import StratifiedKFold

from src.configs.dataset_configs import CLASS_NAMES, RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import run_oof_stacking, tune_oof_multipliers
from src.run_experiment import _fit_fold_predict


def run_ext06_boosted_pipeline(n_splits: int = 10, seed: int = SEED) -> pd.DataFrame:
    """Train 10-fold CV ensemble on dataset 05 (All27) and evaluate on dataset 06."""
    df5 = load_dataset("05")
    df6 = load_dataset("06")
    y5, le = encode_labels(df5)
    y6, _ = encode_labels(df6)

    ord_map = {"CN": 0.0, "MCI": 1.0, "AD": 2.0}
    y5_ord = df5["DX"].map(ord_map).to_numpy()

    X5 = build_feature_matrix(df5, "All27")
    X6 = build_feature_matrix(df6, "All27", age_align_ref=df5)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 1. Base models
    base_models = [
        "catboost_optuna",
        "catboost_sqrt_balanced",
        "lgbm_ext06",
        "xgb_ext06",
        "et_med_noind",
        "lr_iterimp",
    ]
    oof_dict = {m: np.zeros((len(y5), 3), dtype=np.float64) for m in base_models}
    ext_dict = {m: np.zeros((len(y6), 3), dtype=np.float64) for m in base_models}

    for tr, va in cv.split(X5, y5):
        for m in base_models:
            va_p, ex_p = _fit_fold_predict(
                m, X5.iloc[tr], y5[tr], X5.iloc[va], y5[va], X6, seed=seed
            )
            oof_dict[m][va] = va_p
            ext_dict[m] += ex_p / n_splits

    # 2. Ordinal CatBoostRegressor meta-feature
    oof_ord = np.zeros(len(y5), dtype=np.float64)
    ext_ord = np.zeros(len(y6), dtype=np.float64)
    for tr, va in cv.split(X5, y5):
        reg = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.025,
            depth=4,
            l2_leaf_reg=10,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
        reg.fit(
            X5.iloc[tr],
            y5_ord[tr],
            eval_set=(X5.iloc[va], y5_ord[va]),
            early_stopping_rounds=60,
            verbose=False,
        )
        oof_ord[va] = reg.predict(X5.iloc[va])
        ext_ord += reg.predict(X6) / n_splits

    # 3. 3-seed bagged CatBoost SqrtBalanced
    cb3_oof = np.zeros((len(y5), 3), dtype=np.float64)
    cb3_ext = np.zeros((len(y6), 3), dtype=np.float64)
    seeds = [42, 1024, 2025]
    for s in seeds:
        for tr, va in cv.split(X5, y5):
            clf = CatBoostClassifier(
                iterations=1000,
                learning_rate=0.027,
                depth=4,
                l2_leaf_reg=9.4,
                rsm=0.66,
                random_strength=1.8,
                bagging_temperature=0.73,
                auto_class_weights="SqrtBalanced",
                random_seed=s,
                verbose=0,
                allow_writing_files=False,
            )
            clf.fit(
                X5.iloc[tr],
                y5[tr],
                eval_set=(X5.iloc[va], y5[va]),
                early_stopping_rounds=60,
                verbose=False,
            )
            cb3_oof[va] += clf.predict_proba(X5.iloc[va]) / len(seeds)
            cb3_ext += clf.predict_proba(X6) / (n_splits * len(seeds))

    # 4. Stacking Local 7 models + Blend with CB3Seed
    Z_oof = np.hstack([oof_dict[m] for m in base_models] + [oof_ord[:, None]])
    Z_ext = np.hstack([ext_dict[m] for m in base_models] + [ext_ord[:, None]])
    stack_oof, stack_ext = run_oof_stacking(Z_oof, y5, Z_ext, n_splits=n_splits, C=0.2, seed=seed)

    blend_local_oof = 0.4 * cb3_oof + 0.6 * stack_oof
    blend_local_ext = 0.4 * cb3_ext + 0.6 * stack_ext

    candidates = [
        ("CB_3Seed_All27_SqrtBal", cb3_oof, cb3_ext),
        ("Blend_CB3Seed+StackLocal", blend_local_oof, blend_local_ext),
    ]

    # Optional blend with cached TabPFN_C5 predictions if available
    tp_dir = RESULTS_DIR / "part4_tabpfn_ext06_outputs"
    tp_oof_path = tp_dir / "tabpfn_oof_preds_Blend_TabPFN_C5.csv"
    tp_ext_path = tp_dir / "tabpfn_ext06_preds_Blend_TabPFN_C5.csv"
    if tp_oof_path.exists() and tp_ext_path.exists():
        tp_oof = pd.read_csv(tp_oof_path)[["prob_AD", "prob_CN", "prob_MCI"]].to_numpy()
        tp_ext = pd.read_csv(tp_ext_path)[["prob_AD", "prob_CN", "prob_MCI"]].to_numpy()
        stack_tp_oof, stack_tp_ext = run_oof_stacking(
            np.hstack([Z_oof, tp_oof]), y5, np.hstack([Z_ext, tp_ext]), n_splits=n_splits, C=0.2, seed=seed
        )
        blend_tp_oof = 0.4 * cb3_oof + 0.6 * stack_tp_oof
        blend_tp_ext = 0.4 * cb3_ext + 0.6 * stack_tp_ext
        candidates.append(("Blend_CB3Seed+StackTP", blend_tp_oof, blend_tp_ext))

    out_dir = RESULTS_DIR / "part4_ext06_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, oof_p, ext_p in candidates:
        w, _ = tune_oof_multipliers(oof_p, y5, n_restarts=20, seed=seed)
        for dom, y_t, p in [("Internal_OOF", y5, oof_p), ("External_06", y6, ext_p)]:
            m = compute_classification_metrics(y_t, p, weights=w)
            rows.append({"Model": name, "Domain": dom, **m})

        pred_def = le.inverse_transform(np.argmax(ext_p, axis=1))
        pred_tun = le.inverse_transform(np.argmax(ext_p * w, axis=1))
        slug = name.replace("+", "_")
        pd.DataFrame(
            {
                "SYNTH_ID": df6["SYNTH_ID"],
                "DX_true": df6["DX"],
                "DX_pred_default": pred_def,
                "DX_pred_oof_tuned": pred_tun,
                "prob_AD": ext_p[:, 0],
                "prob_CN": ext_p[:, 1],
                "prob_MCI": ext_p[:, 2],
            }
        ).to_csv(out_dir / f"ext06_preds_{slug}.csv", index=False)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "part4_ext06_catboost_boosted_summary.csv", index=False)
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    run_ext06_boosted_pipeline()
