"""Optional GPU model wrappers (Kaggle T4x2: TabPFN v3.5, TabICL v2, Causilo, RealMLP, ModernNCA)."""

from src.configs.model_configs.gpu_models_config import GPU_MODEL_CONFIGS


def build_gpu_model(model_name: str):
    """Instantiate a GPU tabular model if the optional package is installed."""
    if model_name not in GPU_MODEL_CONFIGS:
        raise KeyError(f"Unknown GPU model '{model_name}'. Available: {list(GPU_MODEL_CONFIGS)}")

    cfg = GPU_MODEL_CONFIGS[model_name]
    try:
        if model_name.startswith("tabpfn"):
            from tabpfn import TabPFNClassifier

            return TabPFNClassifier(**cfg["params"])
        if model_name == "tabicl_v2":
            from tabicl import TabICLClassifier

            return TabICLClassifier(**cfg["params"])
        if model_name.startswith("causilo"):
            from causilo import CausiloClassifier

            return CausiloClassifier(**cfg["params"])
        if model_name == "realmlp_td":
            from pytabkit import RealMLP_TD_Classifier

            return RealMLP_TD_Classifier()
    except ImportError as exc:
        raise ImportError(
            f"GPU model '{model_name}' requires '{cfg['package']}'. "
            f"Install requirements-gpu.txt or run '{cfg['notebook']}' on Kaggle GPU T4x2. "
            "Precomputed CSV outputs are already cached in results/."
        ) from exc

    raise NotImplementedError(
        f"'{model_name}' is defined as a multi-seed PyTorch ensemble in {cfg['notebook']}."
    )
