from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("results/part3_charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# =====================================================================
# Chart 1: Best model of each family vs Baseline LR (Test Macro-F1 & MAUC)
# =====================================================================
labels = [
    "TabPFN v3.5\n(TFM)",
    "GLM + XGB\n(GLM+Boost)",
    "Spline_LogReg\n(Xác suất cổ điển)",
    "ModernNCA_Ens\n(Neural Net)",
    "ET_tuned\n(Cây & GBDT)",
    "LR (Tuned)\n(Tuyến tính)",
    "Baseline LR\n(Mốc gốc)",
][::-1]

f1_vals = [0.5743, 0.5544, 0.5518, 0.5513, 0.5169, 0.4892, 0.4875][::-1]
mauc_vals = [0.7350, 0.7231, 0.7275, 0.7138, 0.7137, 0.7231, 0.7225][::-1]
colors = [
    "#1f77b4",  # TFM
    "#d62728",  # GLM+Boost
    "#9467bd",  # Classic Prob
    "#2ca02c",  # NN
    "#ff7f0e",  # Tree
    "#7f7f7f",  # LR tuned
    "#4a4a4a",  # Baseline LR
][::-1]

base_f1 = 0.4875
base_mauc = 0.7225

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
y = np.arange(len(labels))

# Panel 1: Test Macro-F1
bars1 = ax1.barh(y, f1_vals, color=colors, height=0.62, edgecolor="white", linewidth=0.8)
ax1.axvline(base_f1, color="#222222", linestyle="--", linewidth=1.3, label=f"Baseline LR = {base_f1:.4f}")
ax1.set_yticks(y)
ax1.set_yticklabels(labels, fontsize=9.5, fontweight="medium")
ax1.set_xlim(0.44, 0.625)
ax1.set_xlabel("Test Macro-F1 (cao hơn là tốt hơn)", fontsize=10, fontweight="bold")
ax1.set_title("Test Macro-F1 so với Baseline LR", fontsize=11.5, fontweight="bold", pad=10)
for bar, v in zip(bars1, f1_vals):
    delta = v - base_f1
    txt = f"{v:.4f}" if abs(delta) < 1e-6 else f"{v:.4f} ({delta:+.4f})"
    ax1.text(v + 0.002, bar.get_y() + bar.get_height() / 2, txt,
             va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")

# Panel 2: Test MAUC
bars2 = ax2.barh(y, mauc_vals, color=colors, height=0.62, edgecolor="white", linewidth=0.8)
ax2.axvline(base_mauc, color="#222222", linestyle="--", linewidth=1.3, label=f"Baseline LR = {base_mauc:.4f}")
ax2.set_xlim(0.695, 0.765)
ax2.set_xlabel("Test MAUC (cao hơn là tốt hơn)", fontsize=10, fontweight="bold")
ax2.set_title("Test MAUC so với Baseline LR", fontsize=11.5, fontweight="bold", pad=10)
for bar, v in zip(bars2, mauc_vals):
    delta = v - base_mauc
    txt = f"{v:.4f}" if abs(delta) < 1e-6 else f"{v:.4f} ({delta:+.4f})"
    ax2.text(v + 0.001, bar.get_y() + bar.get_height() / 2, txt,
             va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")

fig.suptitle("Phần 3 (01_mri_summary_dx.csv, test_01 n=435): Đại diện tốt nhất của 6 họ mô hình vs Baseline LR",
             fontsize=12.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT_DIR / "01_part3_family_vs_baseline_lr.png", dpi=180)
plt.close(fig)

# =====================================================================
# Chart 2: Error comparison on test_01 (TabPFN v3.5 vs GLM+XGB vs Spline)
# =====================================================================
err_cats = ["AD ↔ CN\n(Nhảy cóc)", "MCI → CN", "CN → MCI", "AD → MCI", "MCI → AD"]
tabpfn_err = [12, 62, 58, 29, 20]
glmxgb_err = [16, 75, 49, 26, 24]
spline_err = [17, 66, 54, 24, 31]

x = np.arange(len(err_cats))
w = 0.25

fig, ax = plt.subplots(figsize=(10.5, 4.8))
b1 = ax.bar(x - w, tabpfn_err, width=w, color="#1f77b4", label="TabPFN v3.5 (181 lỗi | F1=0.5743)")
b2 = ax.bar(x,     glmxgb_err, width=w, color="#d62728", label="GLM+XGB (190 lỗi | F1=0.5544)")
b3 = ax.bar(x + w, spline_err, width=w, color="#9467bd", label="Spline_LogReg (192 lỗi | F1=0.5518)")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{int(h)}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222222")

ax.set_xticks(x)
ax.set_xticklabels(err_cats, fontsize=9.8, fontweight="medium")
ax.set_ylabel("Số ca đoán sai (trên test_01, n = 435)", fontsize=10, fontweight="bold")
ax.set_ylim(0, 88)
ax.set_title("So sánh phân bố lỗi trên test_01 (OOF-Tuned) — Cả 3 mô hình sai giống nhau 158 ca",
             fontsize=11.5, fontweight="bold", pad=12)
ax.legend(frameon=True, fontsize=9, loc="upper right")

plt.tight_layout()
fig.savefig(OUT_DIR / "02_part3_error_comparison_3models.png", dpi=180)
plt.close(fig)

print("Saved charts to", OUT_DIR.resolve())
