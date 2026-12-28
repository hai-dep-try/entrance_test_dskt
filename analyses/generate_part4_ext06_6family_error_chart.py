"""Generate 6-family error comparison chart and CSV on External Hospital 06 (All27, n=2,175).

Uses exact saved predictions for ModernNCA_Ens (GPU NN) and TabPFN v3.5 Thinking (max),
and deterministically replays GLM+XGBoost_Optuna, Spline_LogReg_All27, ET_All27, and Baseline_LR_All27.
"""

import json
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.configs.dataset_configs import BIO_COLS, RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, load_dataset
from src.models.calibration import tune_oof_multipliers

LABELS = np.array(["AD", "CN", "MCI"])
OUT_DIR = Path("results/part4_charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = OUT_DIR / "03_part4_ext06_6family_error_comparison.png"
OUT_CSV = OUT_DIR / "part4_ext06_6families_error_summary.csv"

df5 = load_dataset("05")
df6 = load_dataset("06")
y5, _ = encode_labels(df5)
y6, _ = encode_labels(df6)
ids6 = df6["SYNTH_ID"].to_numpy()
y_true_str = LABELS[y6]

# Missingness masks on External_06
n_miss = df6[BIO_COLS].isna().sum(axis=1).to_numpy()
mask_0 = n_miss == 0
mask_1_2 = (n_miss >= 1) & (n_miss <= 2)
mask_3p = n_miss >= 3
mask_no_pet = df6["AMYLOID_PET"].isna().to_numpy()
print(
    f"External_06 missingness groups: 0={mask_0.sum()}, 1-2={mask_1_2.sum()}, "
    f">=3={mask_3p.sum()}, missing_AMYLOID_PET={mask_no_pet.sum()}"
)

X5 = build_feature_matrix(df5, "All27")
X6 = build_feature_matrix(df6, "All27", age_align_ref=df5)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
splits = list(cv.split(X5, y5))


def eval_pipeline_ext06(builder):
    oof_p = np.zeros((len(y5), 3), dtype=np.float64)
    ext_p = np.zeros((len(y6), 3), dtype=np.float64)
    for tr, va in splits:
        m = builder()
        m.fit(X5.iloc[tr], y5[tr])
        oof_p[va] = m.predict_proba(X5.iloc[va])
        ext_p += m.predict_proba(X6) / len(splits)
    w, _ = tune_oof_multipliers(oof_p, y5, n_restarts=20, seed=SEED)
    preds = np.argmax(ext_p * w, axis=1)
    return LABELS[preds]


# 1. Load saved predictions for ModernNCA_Ens & TabPFN v3.5 Thinking (aligned by SYNTH_ID)
mnca_df = pd.read_csv(RESULTS_DIR / "part4_gpu_outputs/modernnca_ext06_preds_All27.csv").set_index("SYNTH_ID")
tp_df = pd.read_csv(RESULTS_DIR / "part4_tabpfn_thinking_outputs/tabpfn_thinking_ext06_preds_All27_max.csv").set_index("SYNTH_ID")
pred_mnca = mnca_df.loc[ids6, "y_pred_tuned"].to_numpy()
pred_tp = tp_df.loc[ids6, "DX_pred_oof_tuned"].to_numpy()

# 2. Replay GLM+XGBoost_Optuna using saved best hyperparameters
best_params = json.loads((RESULTS_DIR / "part4_ext06_outputs/glm_boosting_best_params.json").read_text(encoding="utf-8"))
g_p = best_params["glm"]
x_p = best_params["xgboost"]


def make_glm():
    imp = (
        IterativeImputer(estimator=BayesianRidge(), max_iter=15, random_state=SEED, add_indicator=False)
        if g_p["imputer"] == "iterative"
        else SimpleImputer(strategy="median", add_indicator=False)
    )
    if g_p["l1_ratio"] > 0.0:
        lr = LogisticRegression(C=g_p["C"], l1_ratio=g_p["l1_ratio"], solver="saga", max_iter=1500, random_state=SEED)
    else:
        lr = LogisticRegression(C=g_p["C"], solver="lbfgs", max_iter=1000, random_state=SEED)
    return Pipeline([("imp", imp), ("sc", StandardScaler()), ("lr", lr)])


alpha = x_p["alpha"]
oof_gx = np.zeros((len(y5), 3), dtype=np.float64)
ext_gx = np.zeros((len(y6), 3), dtype=np.float64)
for tr, va in splits:
    X_tr, y_tr = X5.iloc[tr], y5[tr]
    X_va = X5.iloc[va]
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    l_tr = np.zeros((len(y_tr), 3), dtype=np.float64)
    for itr, iva in inner_cv.split(X_tr, y_tr):
        g = make_glm().fit(X_tr.iloc[itr], y_tr[itr])
        l_tr[iva] = g.decision_function(X_tr.iloc[iva])
    g_full = make_glm().fit(X_tr, y_tr)
    l_va = g_full.decision_function(X_va)
    l_ex = g_full.decision_function(X6)

    dtr = xgb.DMatrix(X_tr, label=y_tr, base_margin=alpha * l_tr)
    dva = xgb.DMatrix(X_va, label=y5[va], base_margin=alpha * l_va)
    xgb_p = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "eta": x_p["eta"],
        "max_depth": x_p["max_depth"],
        "subsample": x_p["subsample"],
        "colsample_bytree": x_p["colsample_bytree"],
        "reg_lambda": x_p["reg_lambda"],
        "reg_alpha": x_p["reg_alpha"],
        "min_child_weight": x_p["min_child_weight"],
        "seed": SEED,
        "nthread": 4,
    }
    bst = xgb.train(xgb_p, dtr, num_boost_round=800, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)
    oof_gx[va] = bst.predict(dva)
    ext_gx += bst.predict(xgb.DMatrix(X6, base_margin=alpha * l_ex)) / len(splits)

w_gx, _ = tune_oof_multipliers(oof_gx, y5, n_restarts=20, seed=SEED)
pred_gx = LABELS[np.argmax(ext_gx * w_gx, axis=1)]

# 3. Replay Spline_LogReg_All27, ET_All27, Baseline_LR_All27
pred_spline = eval_pipeline_ext06(
    lambda: Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
        ("sp", SplineTransformer(n_knots=3, degree=3)),
        ("lr", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])
)
pred_et = eval_pipeline_ext06(
    lambda: Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("et", ExtraTreesClassifier(n_estimators=300, max_depth=12, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ])
)
pred_lr = eval_pipeline_ext06(
    lambda: Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])
)

models = [
    ("ModernNCA_Ens\n(GPU NN)", pred_mnca, "#059669"),
    ("TabPFN v3.5\n(Thinking)", pred_tp, "#1d4ed8"),
    ("GLM+XGB\n(Optuna)", pred_gx, "#dc2626"),
    ("Spline_LR\n(Xác suất)", pred_spline, "#7c3aed"),
    ("ET_All27\n(Cây)", pred_et, "#f59e0b"),
    ("Baseline LR\n(Mốc chuẩn)", pred_lr, "#475569"),
]

# Compute exact breakdown & shared errors
rows = []
all_wrong = np.ones(len(y_true_str), dtype=bool)
print("\n6-FAMILY EXTERNAL_06 (ALL27, n=2,175) ERROR BREAKDOWN:")
for name, pred, color in models:
    wrong = y_true_str != pred
    all_wrong &= wrong
    f1 = float(f1_score(y_true_str, pred, labels=LABELS, average="macro"))
    ad_cn = int(((y_true_str == "AD") & (pred == "CN")).sum() + ((y_true_str == "CN") & (pred == "AD")).sum())
    mci_cn = int(((y_true_str == "MCI") & (pred == "CN")).sum())
    cn_mci = int(((y_true_str == "CN") & (pred == "MCI")).sum())
    ad_mci = int(((y_true_str == "AD") & (pred == "MCI")).sum())
    mci_ad = int(((y_true_str == "MCI") & (pred == "AD")).sum())
    tot = int(wrong.sum())
    r0 = float(wrong[mask_0].mean() * 100)
    r12 = float(wrong[mask_1_2].mean() * 100)
    r3p = float(wrong[mask_3p].mean() * 100)
    rpet = float(wrong[mask_no_pet].mean() * 100)
    clean_name = name.replace("\n", " ")
    rows.append({
        "Model": clean_name,
        "Macro_F1": round(f1, 4),
        "Total_Errors": tot,
        "Error_Rate_Pct": round(tot / len(y_true_str) * 100, 2),
        "AD_CN": ad_cn,
        "MCI_CN": mci_cn,
        "CN_MCI": cn_mci,
        "AD_MCI": ad_mci,
        "MCI_AD": mci_ad,
        "Err_Rate_Miss0_Pct": round(r0, 2),
        "Err_Rate_Miss1_2_Pct": round(r12, 2),
        "Err_Rate_Miss3p_Pct": round(r3p, 2),
        "Err_Rate_MissPET_Pct": round(rpet, 2),
    })
    print(
        f"  {clean_name:24s} | F1={f1:.4f} | Tot={tot:4d} ({tot/len(y_true_str)*100:5.2f}%) | "
        f"AD<->CN={ad_cn:2d} | Miss0={r0:5.2f}% | Miss1-2={r12:5.2f}% | Miss3+={r3p:5.2f}% | NoPET={rpet:5.2f}%"
    )

shared_all6 = int(all_wrong.sum())
print(f"SHARED ERRORS ACROSS ALL 6 FAMILIES (Ext06, n=2,175): {shared_all6} ({shared_all6/len(y_true_str)*100:.2f}%)")

out_df = pd.DataFrame(rows)
out_df["Shared_All6_Errors"] = shared_all6
out_df.to_csv(OUT_CSV, index=False)
print(f"Saved CSV -> {OUT_CSV}")

# Plot crisp 1x2 figure (NO em-dashes, NO LogLoss, NO Accuracy)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.05, 1.35]})

m_labels = [m[0] for m in models]
m_colors = [m[2] for m in models]
totals = [r["Total_Errors"] for r in rows]
adcn_vals = [r["AD_CN"] for r in rows]
x_m = np.arange(len(models))

# Panel A: Total errors & AD <-> CN jumps
ax1.bar(x_m, totals, width=0.58, color=m_colors, alpha=0.88, edgecolor="white", label="Tổng ca sai")
ax1.bar(x_m, adcn_vals, width=0.58, color="#111827", alpha=0.80, edgecolor="white", label="Lỗi nhảy cóc AD ↔ CN")
for i, (t, a) in enumerate(zip(totals, adcn_vals)):
    ax1.text(i, t + 14, f"{t}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6))
    ax1.text(i, a / 2, f"{a}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")
ax1.axhline(totals[-1], color="#111827", linestyle="--", linewidth=1.1, alpha=0.65)
ax1.set_xticks(x_m)
ax1.set_xticklabels(m_labels, fontsize=8.0)
ax1.set_ylim(0, 1140)
ax1.set_ylabel("Số ca sai (trên External 06, n = 2.175)", fontsize=9.8, fontweight="bold")
ax1.set_title(f"A. Tổng lỗi & AD ↔ CN (chung {shared_all6} ca sai ở cả 6 họ)", fontsize=10.5, fontweight="bold", pad=10)
ax1.legend(fontsize=8.2, loc="upper left", frameon=True)
ax1.grid(axis="x", visible=False)

# Panel B: Error rate (%) by missing biomarker count across 6 families
grp_labels = [
    f"Đủ 5 biomarker\n(n = {int(mask_0.sum())})",
    f"Thiếu 1 đến 2\n(n = {int(mask_1_2.sum())})",
    f"Thiếu ≥ 3\n(n = {int(mask_3p.sum())})",
    f"Thiếu AMYLOID_PET\n(n = {int(mask_no_pet.sum())})",
]
x_g = np.arange(len(grp_labels))
w = 0.13
for j, (name, _, color) in enumerate(models):
    vals = [
        rows[j]["Err_Rate_Miss0_Pct"],
        rows[j]["Err_Rate_Miss1_2_Pct"],
        rows[j]["Err_Rate_Miss3p_Pct"],
        rows[j]["Err_Rate_MissPET_Pct"],
    ]
    offset = (j - (len(models) - 1) / 2) * w
    bars = ax2.bar(x_g + offset, vals, width=w, color=color, alpha=0.90,
                   label=f"{name.replace(chr(10), ' ')} (F1={rows[j]['Macro_F1']:.3f})")
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#222222", rotation=90)

ax2.set_xticks(x_g)
ax2.set_xticklabels(grp_labels, fontsize=8.8, fontweight="bold")
ax2.set_ylim(28, 56)
ax2.set_ylabel("Tỷ lệ đoán sai (%)", fontsize=9.8, fontweight="bold")
ax2.set_title("B. Tỷ lệ lỗi theo mức độ thiếu biomarker CSF/PET", fontsize=10.5, fontweight="bold", pad=10)
ax2.legend(fontsize=7.3, loc="upper left", ncol=2, frameon=True)
ax2.grid(axis="x", visible=False)

fig.suptitle("Đối chứng cấu trúc lỗi trên External Hospital 06 giữa 6 họ mô hình (All27, OOF-Tuned)",
             fontsize=12.4, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.935])
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print(f"Saved PNG -> {OUT_PNG}")
