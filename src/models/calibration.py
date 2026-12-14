"""Post-processing probability calibration and OOF stacking."""

from typing import Tuple
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.configs.dataset_configs import SEED


def tune_oof_multipliers(
    oof_proba: np.ndarray,
    y_true: np.ndarray,
    n_restarts: int = 15,
    seed: int = SEED,
) -> Tuple[np.ndarray, float]:
    """Optimize per-class probability multipliers on OOF predictions to maximize Macro-F1."""
    n_classes = oof_proba.shape[1]

    def loss_fn(weights: np.ndarray) -> float:
        w = np.maximum(weights, 1e-4)
        preds = np.argmax(oof_proba * w, axis=1)
        return -float(f1_score(y_true, preds, average="macro"))

    best_w = np.ones(n_classes, dtype=np.float64)
    best_score = -loss_fn(best_w)

    rng = np.random.default_rng(seed)
    inits = [np.ones(n_classes)] + [
        rng.uniform(0.5, 2.0, size=n_classes) for _ in range(n_restarts)
    ]
    for init_w in inits:
        res = minimize(loss_fn, init_w, method="Nelder-Mead", options={"maxiter": 500})
        if -res.fun > best_score:
            best_score = -float(res.fun)
            best_w = np.maximum(res.x, 1e-4)

    best_w = best_w / best_w.mean()
    return best_w, best_score


def run_oof_stacking(
    Z_oof: np.ndarray,
    y_true: np.ndarray,
    Z_ext: np.ndarray,
    n_splits: int = 10,
    C: float = 0.2,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 10-fold LogisticRegression meta-learner on OOF features without leakage."""
    n_classes = len(np.unique(y_true))
    stack_oof = np.zeros((len(y_true), n_classes), dtype=np.float64)
    stack_ext = np.zeros((len(Z_ext), n_classes), dtype=np.float64)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in cv.split(Z_oof, y_true):
        meta = LogisticRegression(C=C, max_iter=1000, random_state=seed)
        meta.fit(Z_oof[tr_idx], y_true[tr_idx])
        stack_oof[va_idx] = meta.predict_proba(Z_oof[va_idx])
        stack_ext += meta.predict_proba(Z_ext) / n_splits

    return stack_oof, stack_ext
