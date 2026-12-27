"""Regenerate fig_tabpfn_thinking_overview.png keeping ONLY Macro_F1, MAUC, BCA (removing Accuracy)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score

SUMMARY_CSV = Path("results/part4_tabpfn_thinking_outputs/tabpfn_thinking_summary_All27_max.csv")
PREDS_CSV = Path("results/part4_tabpfn_thinking_outputs/tabpfn_thinking_ext06_preds_All27_max.csv")
OUT_PNG = Path("results/part4_tabpfn_thinking_outputs/fig_tabpfn_thinking_overview.png")

summary = pd.read_csv(SUMMARY_CSV)
preds = pd.read_csv(PREDS_CSV)

labels = ["AD", "CN", "MCI"]
y_true = preds["DX_true"].to_numpy()
y_pred = preds["DX_pred_oof_tuned"].to_numpy()
cm = confusion_matrix(y_true, y_pred, labels=labels)
recalls = recall_score(y_true, y_pred, labels=labels, average=None)

sub_oof = summary[(summary["Variant"] == "OOF-Tuned") & (summary["Domain"] == "Internal_OOF")].iloc[0]
sub_ext = summary[(summary["Variant"] == "OOF-Tuned") & (summary["Domain"] == "External_06")].iloc[0]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))

# Panel A: Confusion matrix
ax = axes[0]
im = ax.imshow(cm, cmap="Blues", aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
ax.set_xlabel("Predicted", fontsize=9.8, fontweight="bold")
ax.set_ylabel("True", fontsize=9.8, fontweight="bold")
ax.set_title("External_06 Confusion Matrix\n(All27, effort=max, OOF-Tuned)", fontsize=10.5, fontweight="bold", pad=8)
thresh = cm.max() * 0.55
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                fontsize=11, fontweight="bold", color="white" if cm[i, j] > thresh else "#111827")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Panel B: ONLY Macro-F1, MAUC, BCA (NO Accuracy, NO LogLoss)
ax = axes[1]
metrics = ["Macro-F1", "MAUC", "BCA"]
oof_vals = [float(sub_oof["Macro_F1"]), float(sub_oof["MAUC"]), float(sub_oof["BCA"])]
ext_vals = [float(sub_ext["Macro_F1"]), float(sub_ext["MAUC"]), float(sub_ext["BCA"])]
x = np.arange(len(metrics))
w = 0.34
b1 = ax.bar(x - w / 2, oof_vals, width=w, color="#6ee7b7", label="Internal OOF")
b2 = ax.bar(x + w / 2, ext_vals, width=w, color="#1d4ed8", label="External 06")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax.axhline(0.5437, color="#111827", linestyle="--", linewidth=1.1, label="LR_All27 F1 (0.544)")
ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9.5, fontweight="bold")
ax.set_ylim(0, 0.95)
ax.set_ylabel("Score", fontsize=9.8, fontweight="bold")
ax.set_title("Internal OOF vs External 06\n(3 chỉ số chuẩn)", fontsize=10.5, fontweight="bold", pad=8)
ax.legend(fontsize=7.8, loc="upper right", frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.3)

# Panel C: Per-class recall on External_06
ax = axes[2]
bars = ax.bar(labels, recalls, color=["#dc2626", "#16a34a", "#2563eb"], width=0.58, alpha=0.90)
for bar, val in zip(bars, recalls):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, f"{val:.3f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold")
ax.set_ylim(0, 0.90)
ax.set_ylabel("Recall", fontsize=9.8, fontweight="bold")
ax.set_title("External_06 Recall theo lớp\n(AD ↔ CN = 40 ca)", fontsize=10.5, fontweight="bold", pad=8)
ax.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print(f"Saved -> {OUT_PNG}")
