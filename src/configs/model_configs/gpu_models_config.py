"""GPU model reference configurations (Kaggle T4x2: TabPFN v3.5, TabICL v2, Causilo, RealMLP, ModernNCA)."""

GPU_MODEL_CONFIGS = {
    "tabpfn_v35": {
        "package": "tabpfn==10.3.0",
        "notebook": "notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb",
        "params": {"device": "cuda"},
    },
    "tabpfn_v35_32est": {
        "package": "tabpfn==10.3.0",
        "notebook": "notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb",
        "params": {"n_estimators": 32, "device": "cuda"},
    },
    "tabicl_v2": {
        "package": "tabicl==2.2.1",
        "notebook": "notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb",
        "params": {"n_estimators": 8, "checkpoint_version": "v2-20260212"},
    },
    "causilo_15": {
        "package": "causilo==1.5.1",
        "notebook": "notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb",
        "params": {"mode": "default", "device": "cuda"},
    },
    "causilo_15_light": {
        "package": "causilo==1.5.1",
        "notebook": "notebooks/kaggle/03b_part3_tfm_tabpfn_tabicl_causilo_gpu.ipynb",
        "params": {"mode": "light", "device": "cuda"},
    },
    "realmlp_td": {
        "package": "pytabkit",
        "notebook": "notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb",
        "params": {"model_class": "RealMLP_TD_Classifier"},
    },
    "modernnca_ens": {
        "package": "torch",
        "notebook": "notebooks/kaggle/03a_part3_nn_realmlp_modernnca_gpu.ipynb",
        "params": {"n_seeds": 5, "sr": 0.5, "dropout": 0.15, "d_hidden": 128},
    },
}
