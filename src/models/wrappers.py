"""Unified scikit-learn compatible model factory for CPU models."""

from copy import deepcopy
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
import lightgbm as lgb
import xgboost as xgb

from src.configs.dataset_configs import SEED
from src.configs.model_configs.baseline_config import BASELINE_CONFIGS
from src.configs.model_configs.gbdt_config import GBDT_CONFIGS
from src.configs.model_configs.tree_config import TREE_CONFIGS

ALL_CPU_CONFIGS = {**BASELINE_CONFIGS, **TREE_CONFIGS, **GBDT_CONFIGS}


def _make_imputer(kind: str, seed: int):
    if kind == "median_indicator":
        return SimpleImputer(strategy="median", add_indicator=True)
    if kind == "median_no_indicator":
        return SimpleImputer(strategy="median", add_indicator=False)
    if kind == "iterative_no_indicator":
        return IterativeImputer(
            estimator=BayesianRidge(), max_iter=15, random_state=seed, add_indicator=False
        )
    return None


def build_model(model_name: str, seed: int = SEED):
    """Build a scikit-learn compatible classifier or pipeline from registry."""
    if model_name not in ALL_CPU_CONFIGS:
        raise KeyError(f"Unknown CPU model '{model_name}'. Available: {list(ALL_CPU_CONFIGS)}")

    cfg = deepcopy(ALL_CPU_CONFIGS[model_name])
    family = cfg["family"]
    params = cfg["params"]

    if family == "dummy":
        clf = DummyClassifier(**params)
    elif family == "logreg":
        clf = LogisticRegression(random_state=seed, **params)
    elif family == "rf":
        clf = RandomForestClassifier(random_state=seed, **params)
    elif family == "et":
        clf = ExtraTreesClassifier(random_state=seed, **params)
    elif family == "hgb":
        clf = HistGradientBoostingClassifier(random_state=seed, **params)
    elif family == "catboost":
        clf = CatBoostClassifier(random_seed=seed, **params)
    elif family == "lgbm":
        clf = lgb.LGBMClassifier(random_state=seed, **params)
    elif family == "xgb":
        clf = xgb.XGBClassifier(random_state=seed, **params)
    else:
        raise ValueError(f"Unsupported model family: {family}")

    steps = []
    imputer = _make_imputer(cfg.get("imputer", "native"), seed)
    if imputer is not None:
        steps.append(("imputer", imputer))
    if cfg.get("scaler") == "standard":
        steps.append(("scaler", StandardScaler()))

    if steps:
        steps.append(("clf", clf))
        return Pipeline(steps)
    return clf


def get_early_stopping_rounds(model_name: str):
    """Return early stopping rounds if configured for the model."""
    return ALL_CPU_CONFIGS.get(model_name, {}).get("early_stopping_rounds")
