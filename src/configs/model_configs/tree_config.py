"""Tree ensemble configurations (RandomForest, ExtraTrees, HistGradientBoosting)."""

TREE_CONFIGS = {
    "rf_default_balanced": {
        "family": "rf",
        "imputer": "median_indicator",
        "params": {
            "n_estimators": 300,
            "class_weight": "balanced",
            "n_jobs": 4,
        },
    },
    "rf_tuned": {
        "family": "rf",
        "imputer": "median_indicator",
        "params": {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "class_weight": "balanced_subsample",
            "n_jobs": 4,
        },
    },
    "et_tuned": {
        "family": "et",
        "imputer": "median_indicator",
        "params": {
            "n_estimators": 300,
            "max_depth": 12,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
            "n_jobs": 4,
        },
    },
    "et_med_noind": {
        "family": "et",
        "imputer": "median_no_indicator",
        "params": {
            "n_estimators": 500,
            "max_depth": 12,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "n_jobs": 4,
        },
    },
    "hgb_tuned": {
        "family": "hgb",
        "imputer": "native",
        "params": {
            "learning_rate": 0.05,
            "max_depth": 3,
            "max_iter": 200,
            "min_samples_leaf": 20,
            "class_weight": "balanced",
        },
    },
}
