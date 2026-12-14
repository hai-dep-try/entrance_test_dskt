"""CLI entrypoint to run a single tabular benchmark experiment."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.configs.dataset_configs import CLASS_NAMES, RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, get_dev_test_split, load_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.models.calibration import tune_oof_multipliers
from src.models.wrappers import build_model, get_early_stopping_rounds


def _fit_fold_predict(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_eval: pd.DataFrame,
    seed: int,
):
    clf = build_model(model_name, seed=seed)
    es = get_early_stopping_rounds(model_name)
    if es is not None and not hasattr(clf, "steps"):
        if model_name.startswith("catboost"):
            clf.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=es, verbose=False)
        elif model_name.startswith("lgbm"):
            import lightgbm as lgb

            clf.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(es, verbose=False)],
            )
        elif model_name.startswith("xgb"):
            clf.set_params(early_stopping_rounds=es)
            clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            clf.fit(X_tr, y_tr)
    else:
        clf.fit(X_tr, y_tr)

    va_proba = clf.predict_proba(X_va)
    eval_proba = clf.predict_proba(X_eval)
    return va_proba, eval_proba


def run_single_experiment(
    dataset: str,
    features: str,
    model_name: str,
    folds: int = 5,
    eval_external: bool = False,
    age_align: bool = False,
    seed: int = SEED,
    save_dir: Optional[Path] = None,
) -> List[Dict]:
    """Run CV + test (or external 06) evaluation and return summary rows."""
    df_src = load_dataset(dataset)

    if eval_external:
        df_ext = load_dataset("06")
        y_dev, _ = encode_labels(df_src)
        y_eval, _ = encode_labels(df_ext)
        X_dev = build_feature_matrix(df_src, features)
        X_eval = build_feature_matrix(
            df_ext, features, age_align_ref=df_src if age_align else None
        )
        eval_domain = "External_06"
        eval_ids = df_ext["SYNTH_ID"].to_numpy()
        dev_ids = df_src["SYNTH_ID"].to_numpy()
    else:
        dev_ids, test_ids, y_dev, y_eval = get_dev_test_split(load_dataset("01"), seed=seed)
        df_idx = df_src.set_index("SYNTH_ID")
        df_dev = df_idx.loc[dev_ids].reset_index()
        df_test = df_idx.loc[test_ids].reset_index()
        X_dev = build_feature_matrix(df_dev, features)
        X_eval = build_feature_matrix(df_test, features)
        eval_domain = "Internal_Test"
        eval_ids = test_ids

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_proba = np.zeros((len(y_dev), len(CLASS_NAMES)), dtype=np.float64)
    eval_proba_folds = np.zeros((len(y_eval), len(CLASS_NAMES)), dtype=np.float64)

    for tr_idx, va_idx in cv.split(X_dev, y_dev):
        va_p, ev_p = _fit_fold_predict(
            model_name,
            X_dev.iloc[tr_idx],
            y_dev[tr_idx],
            X_dev.iloc[va_idx],
            y_dev[va_idx],
            X_eval,
            seed=seed,
        )
        oof_proba[va_idx] = va_p
        eval_proba_folds += ev_p / folds

    # Fit on full dev for internal test (standard Part 3/4 protocol) or keep fold-avg for external
    if eval_external:
        eval_proba = eval_proba_folds
    else:
        full_clf = build_model(model_name, seed=seed)
        full_clf.fit(X_dev, y_dev)
        eval_proba = full_clf.predict_proba(X_eval)

    best_w, _ = tune_oof_multipliers(oof_proba, y_dev, seed=seed)

    rows = []
    for variant, weights in [("Default", None), ("OOF-Tuned", best_w)]:
        m_oof = compute_classification_metrics(y_dev, oof_proba, weights=weights)
        m_eval = compute_classification_metrics(y_eval, eval_proba, weights=weights)
        rows.append(
            {
                "Dataset": dataset,
                "Features": features,
                "N_Features": X_dev.shape[1],
                "Model": model_name,
                "Variant": variant,
                "Folds": folds,
                "CV_OOF_Macro_F1": m_oof["Macro_F1"],
                "CV_OOF_MAUC": m_oof["MAUC"],
                "Eval_Domain": eval_domain,
                "Eval_Macro_F1": m_eval["Macro_F1"],
                "Eval_MAUC": m_eval["MAUC"],
                "Eval_BCA": m_eval["BCA"],
                "Eval_Accuracy": m_eval["Accuracy"],
                "Eval_LogLoss": m_eval["LogLoss"],
                "Eval_Recall_AD": m_eval["Recall_AD"],
                "Eval_Recall_CN": m_eval["Recall_CN"],
                "Eval_Recall_MCI": m_eval["Recall_MCI"],
                "Severe_AD_CN": m_eval["Severe_AD_CN"],
            }
        )

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "SYNTH_ID": dev_ids,
                "y_true": y_dev,
                "prob_AD": oof_proba[:, 0],
                "prob_CN": oof_proba[:, 1],
                "prob_MCI": oof_proba[:, 2],
            }
        ).to_csv(save_dir / f"oof_{dataset}_{features}_{model_name}.csv", index=False)
        pd.DataFrame(
            {
                "SYNTH_ID": eval_ids,
                "y_true": y_eval,
                "prob_AD": eval_proba[:, 0],
                "prob_CN": eval_proba[:, 1],
                "prob_MCI": eval_proba[:, 2],
            }
        ).to_csv(save_dir / f"eval_{eval_domain}_{dataset}_{features}_{model_name}.csv", index=False)

    return rows


def main():
    parser = argparse.ArgumentParser(description="Run a single tabular-benchmark experiment.")
    parser.add_argument("--dataset", default="01", choices=["01", "03", "03b", "04", "05"])
    parser.add_argument("--features", default="C1", choices=["C1", "C2a", "C2b", "C3", "C4", "C5", "All27"])
    parser.add_argument("--model", default="catboost_tuned")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--eval-external", action="store_true")
    parser.add_argument("--age-align", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    rows = run_single_experiment(
        dataset=args.dataset,
        features=args.features,
        model_name=args.model,
        folds=args.folds,
        eval_external=args.eval_external,
        age_align=args.age_align,
        seed=args.seed,
        save_dir=args.save_dir or (RESULTS_DIR / "benchmarks" / "runs"),
    )
    df_out = pd.DataFrame(rows)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
