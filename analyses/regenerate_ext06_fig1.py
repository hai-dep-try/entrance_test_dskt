"""Regenerate fig1_oof_vs_ext06_overview.png replacing Panel C (LogLoss) with BCA."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TP_CSV = Path("results/part4_tabpfn_ext06_outputs/part4_tabpfn_ext06_summary.csv")
TREE_CSV = Path("results/part4_ext06_outputs/part4_ext06_summary.csv")
LR_CSV = Path("results/part4_ext06_outputs/part4_ext06_baseline_lr_c5.csv")
OUT_PNG = Path("results/part4_tabpfn_ext06_outputs/fig1_oof_vs_ext06_overview.png")

tp = pd.read_csv(TP_CSV)
tr = pd.read_csv(TREE_CSV)
lr_df = pd.read_csv(LR_CSV)
lr_ext = lr_df[(lr_df["Variant"] == "OOF-Tuned") & (lr_df["Domain"] == "External_06")].iloc[0]

configs = [
    ("TabPFN_C3", "C3\n(NoBio)"),
    ("TabPFN_C4_Native", "C4\nNative"),
    ("TabPFN_C5_Native", "C5\nNative"),
    ("TabPFN_C5_MedianInd", "C5\nMedInd"),
    ("TabPFN_C5_IterImp", "C5\nIterImp"),
    ("Blend_TabPFN_C5", "Blend\nC5"),
]

def get_val(df, cfg, var, dom, col):
    sub = df[(df["Config"] == cfg) & (df["Variant"] == var) & (df["Domain"] == dom)]
    return float(sub[col].iloc[0])

labels = [lbl for _, lbl in configs]
keys = [k for k, _ in configs]
x = np.arange(len(keys))
w = 0.36

cb_f1 = get_val(tr, "CatBoost_C5_MedianInd", "OOF-Tuned", "External_06", "Macro_F1")
cb_mauc = get_val(tr, "CatBoost_C5_MedianInd", "OOF-Tuned", "External_06", "MAUC")
cb_bca = get_val(tr, "CatBoost_C5_MedianInd", "OOF-Tuned", "External_06", "BCA")
cb_adcn = get_val(tr, "CatBoost_C5_MedianInd", "OOF-Tuned", "External_06", "Severe_AD_CN")
lr_f1 = float(lr_ext["Macro_F1"])
lr_mauc = float(lr_ext["MAUC"])
lr_bca = float(lr_ext["BCA"])
lr_adcn = int(lr_ext["Severe_AD_CN"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))

# Panel A: Macro-F1 Internal OOF vs External 06 (OOF-Tuned)
ax = axes[0, 0]
oof_f1 = [get_val(tp, k, "OOF-Tuned", "Internal_OOF", "Macro_F1") for k in keys]
ext_f1 = [get_val(tp, k, "OOF-Tuned", "External_06", "Macro_F1") for k in keys]
b1 = ax.bar(x - w/2, oof_f1, width=w, color="#60a5fa", label="Internal OOF (OOF-Tuned)")
b2 = ax.bar(x + w/2, ext_f1, width=w, color="#1d4ed8", label="External 06 (OOF-Tuned)")
ax.axhline(lr_f1, color="#111827", linestyle="--", linewidth=1.4, label=f"Baseline_LR_C5 ({lr_f1:.4f})")
ax.axhline(cb_f1, color="#dc2626", linestyle=":", linewidth=1.3, label=f"CatBoost_C5_MedInd ({cb_f1:.4f})")
for bar in b2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0.35, 0.66)
ax.set_ylabel("Macro-F1", fontsize=9.5, fontweight="bold")
ax.set_title("A. Macro-F1: Internal OOF vs External 06", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=7.6, loc="lower right", frameon=True)

# Panel B: MAUC Internal OOF vs External 06
ax = axes[0, 1]
oof_mauc = [get_val(tp, k, "OOF-Tuned", "Internal_OOF", "MAUC") for k in keys]
ext_mauc = [get_val(tp, k, "OOF-Tuned", "External_06", "MAUC") for k in keys]
b1 = ax.bar(x - w/2, oof_mauc, width=w, color="#6ee7b7", label="Internal OOF")
b2 = ax.bar(x + w/2, ext_mauc, width=w, color="#059669", label="External 06")
ax.axhline(lr_mauc, color="#111827", linestyle="--", linewidth=1.4, label=f"Baseline_LR_C5 ({lr_mauc:.4f})")
ax.axhline(cb_mauc, color="#dc2626", linestyle=":", linewidth=1.3, label=f"CatBoost_C5_MedInd ({cb_mauc:.4f})")
for bar in b2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0.60, 0.83)
ax.set_ylabel("MAUC", fontsize=9.5, fontweight="bold")
ax.set_title("B. Macro One-vs-Rest AUC (MAUC)", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=7.6, loc="lower right", frameon=True)

# Panel C: BCA on External 06 (replacing LogLoss)
ax = axes[1, 0]
ext_bca = [get_val(tp, k, "OOF-Tuned", "External_06", "BCA") for k in keys]
bars = ax.bar(x, ext_bca, width=0.52, color="#7c3aed", label="TabPFN v3.5 (OOF-Tuned)")
ax.axhline(lr_bca, color="#111827", linestyle="--", linewidth=1.4, label=f"Baseline_LR_C5 ({lr_bca:.4f})")
ax.axhline(cb_bca, color="#dc2626", linestyle=":", linewidth=1.3, label=f"CatBoost_C5_MedInd ({cb_bca:.4f})")
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0.45, 0.61)
ax.set_ylabel("BCA (Balanced Accuracy)", fontsize=9.5, fontweight="bold")
ax.set_title("C. BCA trên External 06 (cao hơn là tốt hơn)", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=7.6, loc="lower right", frameon=True)

# Panel D: Severe AD <-> CN errors on External 06
ax = axes[1, 1]
ext_adcn = [get_val(tp, k, "OOF-Tuned", "External_06", "Severe_AD_CN") for k in keys]
bars = ax.bar(x, ext_adcn, width=0.52, color="#dc2626", label="TabPFN v3.5 (OOF-Tuned)")
ax.axhline(lr_adcn, color="#111827", linestyle="--", linewidth=1.4, label=f"Baseline_LR_C5 ({lr_adcn} ca)")
ax.axhline(cb_adcn, color="#f59e0b", linestyle=":", linewidth=1.3, label=f"CatBoost_C5_MedInd ({int(cb_adcn)} ca)")
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{int(h)}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0, 78)
ax.set_ylabel("Số ca lỗi AD ↔ CN", fontsize=9.5, fontweight="bold")
ax.set_title("D. Số ca nhầm nghiêm trọng AD ↔ CN trên External 06", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=7.6, loc="upper right", frameon=True)

fig.suptitle("Phần 4.3 — TabPFN v3.5 trên External Hospital 06 đối chứng với Baseline LR (C5) & CatBoost", fontsize=12.6, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print("Regenerated ->", OUT_PNG)
