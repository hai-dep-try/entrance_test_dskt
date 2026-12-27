"""Generate 6-model error comparison chart on test_01 (n=435) for Part 3.4 Tier 2."""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.configs.dataset_configs import C1_FEATURES, RESULTS_DIR, SEED
from src.data.loader import encode_labels, load_dataset
from src.models.calibration import tune_oof_multipliers

def apply_class_weights(probs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.argmax(probs * np.asarray(weights), axis=1)

LABELS = np.array(["AD", "CN", "MCI"])
OUT_PNG = Path("results/part3_charts/02_part3_error_comparison_6families.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

df1 = load_dataset("01")
splits_df = pd.read_csv(RESULTS_DIR / "splits/synth_id_splits.csv")
df1 = df1.merge(splits_df[["SYNTH_ID", "split"]], on="SYNTH_ID", how="left")

# Ensure exact feature matrix (encode PTGENDER -> numeric)
df1["PTGENDER"] = (df1["PTGENDER"] == "Male").astype(float)
feats = [c for c in C1_FEATURES if c in df1.columns]

dev = df1[df1["split"] == "dev"].reset_index(drop=True)
test = df1[df1["split"] == "test"].reset_index(drop=True)

X_dev, y_dev = dev[feats].copy(), encode_labels(dev)[0]
X_test, y_test = test[feats].copy(), encode_labels(test)[0]

# Align test ordering with saved tabpfn_test_preds.csv by SYNTH_ID
tp_df = pd.read_csv(RESULTS_DIR / "tabpfn_test_preds.csv").set_index("SYNTH_ID")
mnca_df = pd.read_csv(RESULTS_DIR / "part4_gpu_outputs/modernnca_test_preds_C1_MRI_Baseline.csv").set_index("SYNTH_ID")
et_df = pd.read_csv(RESULTS_DIR / "part4_et_outputs/et_test_preds_C1_MRI_Baseline.csv").set_index("SYNTH_ID")

ids = tp_df.index.tolist()
test_aligned = test.set_index("SYNTH_ID").loc[ids]
X_test = test_aligned[feats].copy()
y_true_str = tp_df.loc[ids, "y_true"].to_numpy()
id_to_idx = {"AD": 0, "CN": 1, "MCI": 2}
y_test = np.array([id_to_idx[v] for v in y_true_str])

# Compute OOF-Tuned test predictions for Baseline LR, Spline_LogReg, GLM+XGB
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(X_dev, y_dev))

def eval_pipeline(builder, use_oof_tune=True):
    oof = np.zeros((len(y_dev), 3))
    tst = np.zeros((len(y_test), 3))
    for tr, va in folds:
        m = builder()
        m.fit(X_dev.iloc[tr], y_dev[tr])
        oof[va] = m.predict_proba(X_dev.iloc[va])
        tst += m.predict_proba(X_test) / 5.0
    if use_oof_tune:
        w, _ = tune_oof_multipliers(oof, y_dev, n_restarts=15, seed=SEED)
        pred = apply_class_weights(tst, w)
    else:
        pred = np.argmax(tst, axis=1)
    return LABELS[pred], f1_score(y_test, pred, average="macro")

pred_lr, f1_lr = eval_pipeline(
    lambda: Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))]),
    use_oof_tune=False,
)
pred_spline, f1_spline = eval_pipeline(
    lambda: Pipeline([("sc", StandardScaler()), ("sp", SplineTransformer(n_knots=3, degree=3)), ("lr", LogisticRegression(C=0.5, max_iter=2000, random_state=SEED))]),
    use_oof_tune=True,
)

# GLM + XGB residual
oof_gx = np.zeros((len(y_dev), 3))
tst_gx = np.zeros((len(y_test), 3))
for tr, va in folds:
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_dev.iloc[tr])
    Xva = sc.transform(X_dev.iloc[va])
    Xte = sc.transform(X_test)
    # inner OOF logits for leak-free residual boosting
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    l_tr = np.zeros((len(tr), 3))
    for itr, iva in inner.split(Xtr, y_dev[tr]):
        g = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr[itr], y_dev[tr][itr])
        l_tr[iva] = g.decision_function(Xtr[iva])
    g_full = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr, y_dev[tr])
    l_va = g_full.decision_function(Xva)
    l_te = g_full.decision_function(Xte)
    dtr = xgb.DMatrix(Xtr, label=y_dev[tr], base_margin=l_tr.ravel())
    dva = xgb.DMatrix(Xva, label=y_dev[va], base_margin=l_va.ravel())
    dte = xgb.DMatrix(Xte, base_margin=l_te.ravel())
    params = {"objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
              "max_depth": 3, "eta": 0.02, "reg_lambda": 15.0, "seed": SEED, "verbosity": 0}
    bst = xgb.train(params, dtr, num_boost_round=400, evals=[(dva, "v")], early_stopping_rounds=40, verbose_eval=False)
    oof_gx[va] = bst.predict(dva)
    tst_gx += bst.predict(dte) / 5.0
w_gx, _ = tune_oof_multipliers(oof_gx, y_dev, n_restarts=15, seed=SEED)
pred_gx_idx = apply_class_weights(tst_gx, w_gx)
pred_gx = LABELS[pred_gx_idx]
f1_gx = f1_score(y_test, pred_gx_idx, average="macro")

# Saved test_01 predictions
pred_tp = tp_df.loc[ids, "y_pred"].to_numpy()
f1_tp = f1_score(y_true_str, pred_tp, average="macro")
pred_et = et_df.loc[ids, "y_pred_default"].to_numpy()
f1_et = f1_score(y_true_str, pred_et, average="macro")
pred_mnca = mnca_df.loc[ids, "y_pred_tuned"].to_numpy()
f1_mnca = f1_score(y_true_str, pred_mnca, average="macro")

models = [
    ("TabPFN v3.5\n(TFM)",      pred_tp,     f1_tp,     "#1f77b4"),
    ("GLM+XGB\n(GLM+Boost)",    pred_gx,     f1_gx,     "#d62728"),
    ("Spline_LR\n(Xác suất)",   pred_spline, f1_spline, "#9467bd"),
    ("ModernNCA\n(GPU NN)",     pred_mnca,   f1_mnca,   "#059669"),
    ("ET_tuned\n(Cây)",         pred_et,     f1_et,     "#ff7f0e"),
    ("Baseline LR\n(Tuyến tính)", pred_lr,   f1_lr,     "#64748b"),
]

# Error categories
def count_errs(pred):
    ad_cn = int(((y_true_str == "AD") & (pred == "CN")).sum() + ((y_true_str == "CN") & (pred == "AD")).sum())
    mci_cn = int(((y_true_str == "MCI") & (pred == "CN")).sum())
    cn_mci = int(((y_true_str == "CN") & (pred == "MCI")).sum())
    ad_mci = int(((y_true_str == "AD") & (pred == "MCI")).sum())
    mci_ad = int(((y_true_str == "MCI") & (pred == "AD")).sum())
    total = int((y_true_str != pred).sum())
    return total, [ad_cn, mci_cn, cn_mci, ad_mci, mci_ad]

# Shared errors across all 6 models
all_wrong = np.ones(len(y_true_str), dtype=bool)
print("6-MODEL TEST_01 ERROR BREAKDOWN (n=435):")
totals = []
matrix = []
for name, pred, f1, _ in models:
    tot, brk = count_errs(pred)
    totals.append(tot)
    matrix.append(brk)
    all_wrong &= (y_true_str != pred)
    print(f"  {name.replace(chr(10), ' '):26s} | F1={f1:.4f} | Total={tot:3d} | AD<->CN={brk[0]:2d} | MCI->CN={brk[1]:2d} | CN->MCI={brk[2]:2d} | AD->MCI={brk[3]:2d} | MCI->AD={brk[4]:2d}")
shared_all6 = int(all_wrong.sum())
print(f"SHARED ERRORS ACROSS ALL 6 MODELS: {shared_all6}")

# Plot 1x2 figure: (A) Total & AD<->CN, (B) Adjacent error categories across 6 models
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.0, 1.55]})

# Panel A: Total errors & AD<->CN jump errors
m_labels = [m[0] for m in models]
m_colors = [m[3] for m in models]
x_m = np.arange(len(models))
adcn_vals = [r[0] for r in matrix]

b_tot = ax1.bar(x_m, totals, width=0.58, color=m_colors, alpha=0.88, edgecolor="white", label="Tổng ca sai")
b_jmp = ax1.bar(x_m, adcn_vals, width=0.58, color="#111827", alpha=0.75, edgecolor="white", label="Lỗi nhảy cóc AD ↔ CN")
for i, (t, a) in enumerate(zip(totals, adcn_vals)):
    ax1.text(i, t + 3.0, f"{t}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827")
    ax1.text(i, a / 2, f"{a}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")
ax1.set_xticks(x_m)
ax1.set_xticklabels(m_labels, fontsize=8.0)
ax1.set_ylim(0, 255)
ax1.set_ylabel("Số ca sai (trên test_01, n = 435)", fontsize=9.8, fontweight="bold")
ax1.set_title(f"A. Tổng lỗi & AD ↔ CN (chung {shared_all6} ca sai ở cả 6 mô hình)", fontsize=10.5, fontweight="bold", pad=10)
ax1.legend(fontsize=8.2, loc="upper left", frameon=True)
ax1.grid(axis="x", visible=False)

# Panel B: Grouped bars of 4 adjacent error categories
cat_names = ["MCI → CN", "CN → MCI", "AD → MCI", "MCI → AD"]
x_c = np.arange(len(cat_names))
w = 0.13
for j, (name, _, f1, color) in enumerate(models):
    vals = matrix[j][1:]
    offset = (j - (len(models) - 1) / 2) * w
    bars = ax2.bar(x_c + offset, vals, width=w, color=color, alpha=0.90,
                   label=f"{name.replace(chr(10), ' ')} (F1={f1:.3f})")
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v}",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#222222")
ax2.set_xticks(x_c)
ax2.set_xticklabels(cat_names, fontsize=9.5, fontweight="bold")
ax2.set_ylim(0, 92)
ax2.set_ylabel("Số ca nhầm liền kề", fontsize=9.8, fontweight="bold")
ax2.set_title("B. Phân bố 4 dạng nhầm liền kề giữa 6 mô hình", fontsize=10.5, fontweight="bold", pad=10)
ax2.legend(fontsize=7.4, loc="upper right", ncol=2, frameon=True)
ax2.grid(axis="x", visible=False)

fig.suptitle("Tầng 2 — Đối chứng cấu trúc lỗi trên test_01 giữa 6 đại diện mô hình (OOF-Tuned)",
             fontsize=12.4, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.935])
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print(f"Saved -> {OUT_PNG}")
