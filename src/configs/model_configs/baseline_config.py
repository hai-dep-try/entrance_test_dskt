"""Baseline and linear model configurations."""

BASELINE_CONFIGS = {
    "dummy_majority": {
        "family": "dummy",
        "params": {"strategy": "most_frequent"},
    },
    "lr_baseline": {
        "family": "logreg",
        "imputer": "median_indicator",
        "scaler": "standard",
        "params": {
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
    },
    "lr_tuned": {
        "family": "logreg",
        "imputer": "median_indicator",
        "scaler": "standard",
        "params": {
            "C": 1.0,
            "l1_ratio": 1.0,
            "solver": "saga",
            "class_weight": "balanced",
            "max_iter": 2000,
        },
    },
    "lr_iterimp": {
        "family": "logreg",
        "imputer": "iterative_no_indicator",
        "scaler": "standard",
        "params": {
            "C": 0.1,
            "max_iter": 1000,
        },
    },
}
