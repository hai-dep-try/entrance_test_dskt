"""Generate intuitive 1x2 boxplot comparing MCI->CN, MCI->MCI, and MCI->AD for TabPFN v3.5."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PREDS_PATH = Path("results/tabpfn_test_preds.csv")
OUT_PNG = Path("results/part3_charts/04_tabpfn_mci_error_boxplot.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PREDS_PATH)
mci = df[df["y_true"] == "MCI"].copy()

groups = [
    ("MCI → CN\n(Đoán nhầm nhẹ hơn)", mci[mci["y_pred"] == "CN"], "#2ca02c"),
    ("MCI → MCI\n(Đoán đúng)",         mci[mci["y_pred"] == "MCI"], "#ff7f0e"),
    ("MCI → AD\n(Đoán nhầm nặng hơn)", mci[mci["y_pred"] == "AD"], "#d62728"),
]

# Print exact counts and medians for report accuracy
print(f"Total MCI in test_01: n={len(mci)}")
for label, sub, _ in groups:
    lbl_clean = label.replace("\n", " ")
    h_med = sub["Hippocampus_ICV_ratio"].median()
    v_med = sub["Ventricles_ICV_ratio"].median()
    print(f"  {lbl_clean}: n={len(sub)}, Hippocampus_med={h_med:.4f}, Ventricles_med={v_med:.4f}")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))

panels = [
    ("Hippocampus_ICV_ratio", 1e3, "Hippocampus / ICV (×10⁻³)",
     "A. Thể tích hồi hải mã (Hippocampus / ICV)\n(Thấp hơn = teo não nhiều hơn)"),
    ("Ventricles_ICV_ratio", 1e2, "Ventricles / ICV (×10⁻²)",
     "B. Thể tích não thất (Ventricles / ICV)\n(Cao hơn = giãn não thất nhiều hơn)"),
]

for ax, (col, scale, ylabel, title) in zip(axes, panels):
    data = [sub[col].dropna().values * scale for _, sub, _ in groups]
    colors = [c for _, _, c in groups]
    xlabels = [f"{lbl}\n(n={len(sub)})" for lbl, sub, _ in groups]

    bp = ax.boxplot(
        data, positions=[1, 2, 3], widths=0.50, patch_artist=True,
        medianprops=dict(color="#111111", linewidth=2.2),
        whiskerprops=dict(color="#333333", linewidth=1.2),
        capprops=dict(color="#333333", linewidth=1.2),
        flierprops=dict(marker="o", markersize=3.5, alpha=0.45, color="#555555"),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor("#222222")

    # Annotate exact raw median above each group
    y_max = max(arr.max() for arr in data)
    y_min = min(arr.min() for arr in data)
    pad = (y_max - y_min) * 0.14
    for pos, (_, sub, _) in zip([1, 2, 3], groups):
        raw_med = sub[col].median()
        ax.text(pos, y_max + pad * 0.35, f"Trung vị: {raw_med:.4f}",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    ax.set_ylim(y_min - pad * 0.45, y_max + pad * 1.15)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(xlabels, fontsize=9.0, fontweight="medium")
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="x", visible=False)

fig.suptitle(
    "Kiểm tra trực quan lỗi lớp MCI trên test_01 (TabPFN v3.5 OOF-Tuned, n = 194 ca MCI)",
    fontsize=12.4, fontweight="bold", y=0.985,
)
plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print(f"Saved -> {OUT_PNG}")
