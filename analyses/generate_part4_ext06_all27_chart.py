"""Generate Part 4.4 External Hospital 06 (All27) chart comparing all 6 model families vs Baseline LR.

Uses ONLY standardized metrics: Macro-F1, MAUC, BCA (NO LogLoss, NO Accuracy).
Replaces the old fig_optuna_2_ext06_comparison.png.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_PNG = Path("results/part4_charts/02_part4_ext06_all27_vs_lr.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

LR_F1 = 0.5437
LR_MAUC = 0.7416
LR_BCA = 0.5415

# (label, ext06_f1, ext06_mauc, ext06_bca, color)
rows = [
    ("Blend 0.7×TabPFN + 0.3×CB", 0.5646, 0.7621, np.nan, "#0f172a"),
    ("ModernNCA_Ens_All27 (GPU)", 0.5636, 0.7523, 0.5568, "#059669"),
    ("TabPFN v3.5 Thinking (max)", 0.5615, 0.7611, 0.5521, "#1d4ed8"),
    ("GLM+XGBoost_Optuna", 0.5571, 0.7515, 0.5512, "#dc2626"),
    ("GLM+CatBoost_Optuna", 0.5548, 0.7510, 0.5500, "#ef4444"),
    ("Spline_LogReg_All27", 0.5528, 0.7480, 0.5454, "#7c3aed"),
    ("RealMLP_TD_All27 (GPU)", 0.5490, 0.7510, 0.5476, "#10b981"),
    ("Baseline_LR_All27 (Mốc)", 0.5437, 0.7416, 0.5415, "#475569"),
    ("ET_All27 (Cây)", 0.5419, 0.7493, 0.5318, "#f59e0b"),
    ("LGBM_All27 (GBDT)", 0.5397, 0.7430, 0.5355, "#fb923c"),
    ("QDA_Reg03_All27", 0.5223, 0.7363, 0.5166, "#a855f7"),
    ("Poly2_LogReg_All27", 0.5154, 0.7171, 0.5130, "#c084fc"),
]

# Reverse so highest sits on top
rows = rows[::-1]
labels = [r[0] for r in rows]
f1s = [r[1] for r in rows]
maucs = [r[2] for r in rows]
bcas = [r[3] for r in rows]
colors = [r[4] for r in rows]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.18, 1.0]})
y = np.arange(len(rows))

# Panel A: Ext06 Macro-F1 + Δ vs Baseline LR
bars = ax1.barh(y, f1s, height=0.66, color=colors, alpha=0.90, edgecolor="white")
ax1.axvline(LR_F1, color="#111827", linestyle="--", linewidth=1.6, label=f"Baseline LR ({LR_F1:.4f})")
for bar, val in zip(bars, f1s):
    delta = val - LR_F1
    sign = "+" if delta > 0 else ""
    tag = f"{val:.4f}" if abs(delta) < 1e-6 else f"{val:.4f} ({sign}{delta:.4f})"
    txt_color = "#065f46" if delta > 0 else ("#111827" if abs(delta) < 1e-6 else "#991b1b")
    ax1.text(val + 0.0012, bar.get_y() + bar.get_height() / 2, tag,
             va="center", ha="left", fontsize=7.6, fontweight="bold", color=txt_color,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))

ax1.set_yticks(y)
ax1.set_yticklabels(labels, fontsize=8.6, fontweight="bold")
ax1.set_xlim(0.500, 0.594)
ax1.set_xlabel("Ext06 Macro-F1 (OOF-Tuned)", fontsize=9.8, fontweight="bold")
ax1.set_title("A. Ext06 Macro-F1 & Δ so với Baseline LR", fontsize=10.8, fontweight="bold", pad=10)
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.0, frameon=True)
ax1.grid(axis="y", visible=False)

# Panel B: Ext06 MAUC & BCA
h = 0.34
b_mauc = ax2.barh(y + h / 2, maucs, height=h, color="#0284c7", alpha=0.88, label="Ext06 MAUC")
bca_plot = [v if not np.isnan(v) else 0.0 for v in bcas]
b_bca = ax2.barh(y - h / 2, bca_plot, height=h, color="#d97706", alpha=0.88, label="Ext06 BCA")
ax2.axvline(LR_MAUC, color="#0369a1", linestyle="--", linewidth=1.1, alpha=0.8, label=f"LR MAUC ({LR_MAUC:.4f})")
ax2.axvline(LR_BCA, color="#b45309", linestyle=":", linewidth=1.2, alpha=0.8, label=f"LR BCA ({LR_BCA:.4f})")

for bar, val in zip(b_mauc, maucs):
    ax2.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
             va="center", ha="left", fontsize=6.8, color="#0c4a6e", fontweight="bold")
for bar, val in zip(b_bca, bcas):
    if np.isnan(val):
        bar.set_visible(False)
        ax2.text(0.503, bar.get_y() + bar.get_height() / 2, "BCA: —",
                 va="center", ha="left", fontsize=6.6, color="#64748b", style="italic")
    else:
        ax2.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                 va="center", ha="left", fontsize=6.8, color="#78350f", fontweight="bold")

ax2.set_xlim(0.50, 0.805)
ax2.set_xlabel("Score (cao hơn là tốt hơn)", fontsize=9.8, fontweight="bold")
ax2.set_title("B. Ext06 MAUC & BCA đối chứng với Baseline LR", fontsize=10.8, fontweight="bold", pad=10)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.8, frameon=True)
ax2.grid(axis="y", visible=False)

fig.suptitle("Phần 4.4 — Đối chứng 6 họ mô hình trên External Hospital 06 (All27, n = 2.175, OOF-Tuned)",
             fontsize=12.6, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.06, 1, 0.94])
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print(f"Saved -> {OUT_PNG}")
