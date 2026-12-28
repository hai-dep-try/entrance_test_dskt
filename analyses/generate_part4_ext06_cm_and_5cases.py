"""Generate 2x3 confusion matrix figure for all 6 families on External_06 (All27)
and extract 5 representative cases where ALL 6 families predict wrong.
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.configs.dataset_configs import BIO_COLS, RESULTS_DIR, SEED
from src.data.features import build_feature_matrix
from src.data.loader import encode_labels, load_dataset
from src.models.calibration import tune_oof_multipliers

LABELS = ["AD", "CN", "MCI"]
LABELS_ARR = np.array(LABELS)
OUT_DIR = Path("results/part4_charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = OUT_DIR / "04_part4_ext06_6family_confusion_matrices.png"
OUT_CASES_CSV = OUT_DIR / "part4_ext06_5_shared_error_cases.csv"

df5 = load_dataset("05")
df6 = load_dataset("06")
y5, _ = encode_labels(df5)
y6, _ = encode_labels(df6)
ids6 = df6["SYNTH_ID"].to_numpy()
y_true_str = LABELS_ARR[y6]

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
    return LABELS_ARR[preds], ext_p


# 1. Load saved predictions for ModernNCA_Ens & TabPFN v3.5 Thinking
mnca_df = pd.read_csv(RESULTS_DIR / "part4_gpu_outputs/modernnca_ext06_preds_All27.csv").set_index("SYNTH_ID").loc[ids6]
tp_df = pd.read_csv(RESULTS_DIR / "part4_tabpfn_thinking_outputs/tabpfn_thinking_ext06_preds_All27_max.csv").set_index("SYNTH_ID").loc[ids6]
pred_mnca = mnca_df["y_pred_tuned"].to_numpy()
prob_mnca = mnca_df[["prob_AD", "prob_CN", "prob_MCI"]].to_numpy()
pred_tp = tp_df["DX_pred_oof_tuned"].to_numpy()
prob_tp = tp_df[["prob_AD", "prob_CN", "prob_MCI"]].to_numpy()

# 2. Replay GLM+XGBoost_Optuna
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
pred_gx = LABELS_ARR[np.argmax(ext_gx * w_gx, axis=1)]

# 3. Replay Spline_LR, ET_All27, Baseline_LR
pred_spline, prob_spline = eval_pipeline_ext06(
    lambda: Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
        ("sp", SplineTransformer(n_knots=3, degree=3)),
        ("lr", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])
)
pred_et, prob_et = eval_pipeline_ext06(
    lambda: Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("et", ExtraTreesClassifier(n_estimators=300, max_depth=12, class_weight="balanced", random_state=SEED, n_jobs=-1)),
    ])
)
pred_lr, prob_lr = eval_pipeline_ext06(
    lambda: Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)),
    ])
)

models = [
    ("ModernNCA_Ens (GPU NN)", pred_mnca, prob_mnca, "Greens"),
    ("TabPFN v3.5 (Thinking)", pred_tp, prob_tp, "Blues"),
    ("GLM+XGB (Optuna)", pred_gx, ext_gx, "Reds"),
    ("Spline_LR (Xác suất)", pred_spline, prob_spline, "Purples"),
    ("ET_All27 (Cây)", pred_et, prob_et, "Oranges"),
    ("Baseline LR (Mốc chuẩn)", pred_lr, prob_lr, "Greys"),
]

# Plot 2x3 confusion matrices (NO em-dashes, NO LogLoss, NO Accuracy)
plt.rcParams.update({"font.family": "DejaVu Sans"})
fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.0))
axes_flat = axes.ravel()

for ax, (title, pred, prob, cmap) in zip(axes_flat, models):
    cm = confusion_matrix(y_true_str, pred, labels=LABELS)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / row_sums * 100.0
    f1 = f1_score(y_true_str, pred, labels=LABELS, average="macro")
    bca = balanced_accuracy_score(y_true_str, pred)
    mauc = roc_auc_score(y6, prob / np.clip(prob.sum(axis=1, keepdims=True), 1e-12, None), multi_class="ovr", average="macro")
    adcn = int(cm[0, 1] + cm[1, 0])

    im = ax.imshow(cm_pct, cmap=cmap, vmin=0, vmax=75, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(LABELS, fontsize=9.2, fontweight="bold")
    ax.set_yticks(range(3))
    ax.set_yticklabels(LABELS, fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Nhãn dự đoán", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Nhãn thực tế", fontsize=9.0, fontweight="bold")
    ax.set_title(
        f"{title}\nF1={f1:.4f} | MAUC={mauc:.4f} | BCA={bca:.4f} | AD↔CN={adcn}",
        fontsize=9.4,
        fontweight="bold",
        pad=8,
    )

    for i in range(3):
        for j in range(3):
            cnt = cm[i, j]
            pct = cm_pct[i, j]
            txt_color = "white" if pct >= 42 else "#111827"
            ax.text(
                j, i, f"{cnt}\n({pct:.1f}%)",
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=txt_color
            )

    # Highlight severe AD <-> CN jump cells with dashed crimson border
    for (ri, ci) in [(0, 1), (1, 0)]:
        rect = plt.Rectangle((ci - 0.48, ri - 0.48), 0.96, 0.96, fill=False, edgecolor="#dc2626", linewidth=1.8, linestyle="--")
        ax.add_patch(rect)

fig.suptitle(
    "Ma trận nhầm lẫn của cả 6 họ mô hình trên External Hospital 06 (All27, n = 2.175, OOF-Tuned)",
    fontsize=12.8, fontweight="bold", y=0.985,
)
plt.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print(f"Saved 6-family CM PNG -> {OUT_PNG}")

# ------------------------------------------------------------------
# Extract 5 representative shared-error cases where ALL 6 predict WRONG
# ------------------------------------------------------------------
preds_mat = np.column_stack([m[1] for m in models])
all_wrong_mask = np.all(preds_mat != y_true_str[:, None], axis=1)
all_same_wrong_mask = all_wrong_mask & np.all(preds_mat == preds_mat[:, [0]], axis=1)
print(f"Shared wrong (all 6 wrong): {int(all_wrong_mask.sum())} | Unanimous same wrong label: {int(all_same_wrong_mask.sum())}")

# Print unanimous counts by (true -> pred)
shared_df = df6.copy().reset_index(drop=True)
shared_df["y_true"] = y_true_str
shared_df["unanimous_pred"] = preds_mat[:, 0]
shared_df["n_missing_bio"] = df6[BIO_COLS].isna().sum(axis=1).to_numpy()
for idx, (mname, pred, prob, _) in enumerate(models):
    short = mname.split()[0]
    shared_df[f"pred_{short}"] = pred

unanimous_df = shared_df[all_same_wrong_mask].copy()
print("\nUnanimous 6/6 wrong breakdown (true -> pred):")
print(unanimous_df.groupby(["y_true", "unanimous_pred"]).size().to_string())

# Pick 5 diverse representative unanimous 6/6 wrong cases (1 per major clinical error pattern)
# Rank by mean probability assigned to the WRONG unanimous label (most confident shared errors!)
mean_probs = np.mean([m[2] for m in models], axis=0)
label_to_col = {"AD": 0, "CN": 1, "MCI": 2}
unanimous_df["mean_prob_wrong"] = [
    float(mean_probs[r_idx, label_to_col[unanimous_df.loc[r_idx, "unanimous_pred"]]])
    for r_idx in unanimous_df.index
]

target_patterns = [
    ("AD", "CN"),
    ("CN", "AD"),
    ("AD", "MCI"),
    ("MCI", "CN"),
    ("MCI", "AD"),
]

picked_rows = []
for t_lbl, p_lbl in target_patterns:
    sub = unanimous_df[(unanimous_df["y_true"] == t_lbl) & (unanimous_df["unanimous_pred"] == p_lbl)]
    if len(sub) == 0:
        # fallback to all_wrong_mask with mode prediction
        print(f"[WARN] No unanimous {t_lbl}->{p_lbl}, checking majority...")
        continue
    # Pick highest mean_prob_wrong (clearest canonical example!)
    row = sub.sort_values("mean_prob_wrong", ascending=False).iloc[0]
    picked_rows.append({
        "Pattern": f"{t_lbl} -> {p_lbl}",
        "SYNTH_ID": row["SYNTH_ID"],
        "y_true": t_lbl,
        "Pred_6of6": p_lbl,
        "Mean_Prob_Wrong": round(float(row["mean_prob_wrong"]), 3),
        "AGE": round(float(row["AGE"]), 1),
        "Hippo_ICV": round(float(row["Hippocampus_ICV_ratio"]), 5),
        "Vent_ICV": round(float(row["Ventricles_ICV_ratio"]), 5),
        "ABETA": "NaN" if pd.isna(row["ABETA"]) else round(float(row["ABETA"]), 1),
        "TAU": "NaN" if pd.isna(row["TAU"]) else round(float(row["TAU"]), 1),
        "AMYLOID_PET": "NaN" if pd.isna(row["AMYLOID_PET"]) else round(float(row["AMYLOID_PET"]), 3),
        "N_Missing_Bio": int(row["n_missing_bio"]),
        "MMSE_hidden": round(float(row["MMSE"]), 2) if "MMSE" in row.index and pd.notna(row["MMSE"]) else "N/A",
    })

cases_df = pd.DataFrame(picked_rows)
cases_df.to_csv(OUT_CASES_CSV, index=False)
print(f"\nSaved 5 cases -> {OUT_CASES_CSV}")
print(cases_df.to_string(index=False))

# Also compute class medians on df6 for immediate context!
print("\nExternal_06 class medians (context):")
print(df6.groupby("DX")[["AGE", "Hippocampus_ICV_ratio", "Ventricles_ICV_ratio", "ABETA", "TAU", "AMYLOID_PET", "MMSE"]].median().round(4).to_string())
