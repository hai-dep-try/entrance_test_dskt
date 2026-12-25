from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
SPLIT_PATH = Path("results/splits/synth_id_splits.csv")

OUT_P1 = Path("results/part1_eda_charts")
OUT_P2 = Path("results/part2_missing_charts")
OUT_P3 = Path("results/part3_charts")
for d in (OUT_P1, OUT_P2, OUT_P3):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Load splits (dev only for EDA & dev_05 missingness to prevent leakage)
splits = pd.read_csv(SPLIT_PATH)
dev_ids = set(splits.loc[splits["split"] == "dev", "SYNTH_ID"])

df01 = pd.read_csv(DATA_DIR / "01_mri_summary_dx.csv")
dev01 = df01[df01["SYNTH_ID"].isin(dev_ids)].copy()

df05 = pd.read_csv(DATA_DIR / "05_multimodal_missing.csv")
dev05 = df05[df05["SYNTH_ID"].isin(dev_ids)].copy()

df06 = pd.read_csv(DATA_DIR / "06_external_hospital.csv")

# =====================================================================
# Chart 1: Part 1 EDA Story (1x3 figure on dev_01, n=1,740)
# =====================================================================
dx_order = ["CN", "MCI", "AD"]
dx_colors = {"CN": "#2ca02c", "MCI": "#ff7f0e", "AD": "#d62728"}

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

# Panel A: Class distribution on dev_01
ax = axes[0]
counts = dev01["DX"].value_counts().reindex(dx_order)
pcts = counts / len(dev01) * 100
bars = ax.bar(dx_order, pcts.values, color=[dx_colors[k] for k in dx_order],
              width=0.58, edgecolor="white", linewidth=1.0)
for bar, c, p in zip(bars, counts.values, pcts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, p + 1.2,
            f"{p:.1f}%\n(n={c})", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color="#222222")
ax.set_ylim(0, 56)
ax.set_ylabel("Tỷ lệ mẫu (%)", fontsize=10, fontweight="bold")
ax.set_title("A. Mất cân bằng lớp DX (dev_01)", fontsize=11, fontweight="bold", pad=10)
ax.grid(axis="x", visible=False)

# Panel B: Violin + Boxplot of Hippocampus_ICV_ratio across DX
ax = axes[1]
groups = [dev01.loc[dev01["DX"] == d, "Hippocampus_ICV_ratio"].dropna().values * 1e3 for d in dx_order]
parts = ax.violinplot(groups, positions=[1, 2, 3], showmeans=False, showmedians=False, showextrema=False)
for body, d in zip(parts["bodies"], dx_order):
    body.set_facecolor(dx_colors[d])
    body.set_edgecolor("#333333")
    body.set_alpha(0.55)
bp = ax.boxplot(groups, positions=[1, 2, 3], widths=0.22, patch_artist=True,
                medianprops=dict(color="#111111", linewidth=2.0),
                whiskerprops=dict(color="#333333", linewidth=1.2),
                capprops=dict(color="#333333", linewidth=1.2),
                flierprops=dict(marker=".", markersize=3, alpha=0.35, color="#444444"))
for patch, d in zip(bp["boxes"], dx_order):
    patch.set_facecolor("white")
    patch.set_edgecolor("#222222")
    patch.set_alpha(0.9)
means = [np.mean(g) for g in groups]
ax.plot([1, 2, 3], means, color="#1f77b4", marker="o", markersize=5.5, linewidth=1.5,
        linestyle=":", label="Trung bình lớp")
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(dx_order, fontsize=10, fontweight="bold")
ax.set_ylabel("Hippocampus / ICV (×10⁻³)", fontsize=10, fontweight="bold")
ax.set_title("B. Teo não đơn điệu nhưng MCI chồng lấn", fontsize=11, fontweight="bold", pad=10)
ax.legend(fontsize=8.5, frameon=True, loc="upper right")
ax.grid(axis="x", visible=False)

# Panel C: Raw vs *_ICV_ratio correlation + inset-like annotation for ICV by sex
ax = axes[2]
corr_pairs = [
    ("Ventricles", "Ventricles_ICV_ratio"),
    ("Entorhinal", "Entorhinal_ICV_ratio"),
    ("Hippocampus", "Hippocampus_ICV_ratio"),
]
pair_labels = ["Ventricles\nvs ICV ratio", "Entorhinal\nvs ICV ratio", "Hippocampus\nvs ICV ratio"]
corrs = [dev01[a].corr(dev01[b]) for a, b in corr_pairs]
y = np.arange(len(pair_labels))[::-1]
bars_c = ax.barh(y, corrs, color=["#d62728", "#ff7f0e", "#1f77b4"], height=0.52, edgecolor="white")
for bar, r in zip(bars_c, corrs):
    ax.text(r + 0.008, bar.get_y() + bar.get_height() / 2, f"r = {r:.4f}",
            va="center", ha="left", fontsize=9.2, fontweight="bold", color="#222222")
ax.set_yticks(y)
ax.set_yticklabels(pair_labels, fontsize=9.5, fontweight="medium")
ax.set_xlim(0.7, 1.13)
ax.axvline(0.8, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
ax.set_xlabel("Hệ số tương quan Pearson (r)", fontsize=10, fontweight="bold")
ax.set_title("C. Đa cộng tuyến gốc vs *_ICV_ratio", fontsize=11, fontweight="bold", pad=10)

male_icv = dev01.loc[dev01["PTGENDER"] == "Male", "ICV"].mean() / 1e6
female_icv = dev01.loc[dev01["PTGENDER"] == "Female", "ICV"].mean() / 1e6
ax.set_ylim(-0.9, 2.55)
ax.text(0.5, 0.04,
        f"ICV trung bình: Nam {male_icv:.3f}M > Nữ {female_icv:.3f}M",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=8.6, color="#222222",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f6f9", edgecolor="#cbd5e1"))
ax.grid(axis="y", visible=False)

fig.suptitle("Phần 1 — 3 phát hiện EDA chính trên dev_01 (01_mri_summary_dx.csv, n = 1.740)",
             fontsize=13, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT_P1 / "01_eda_dev01_story.png", dpi=180)
plt.close(fig)

# =====================================================================
# Chart 2: Part 2 Missingness Story (05 vs 06 + Heatmap by DX on dev_05)
# =====================================================================
bio_cols = ["FDG", "AMYLOID_PET", "PTAU", "TAU", "ABETA"]
miss_05 = [df05[c].isna().mean() * 100 for c in bio_cols]
miss_06 = [df06[c].isna().mean() * 100 for c in bio_cols]
any_miss_05 = df05[bio_cols].isna().any(axis=1).mean() * 100
any_miss_06 = df06[bio_cols].isna().any(axis=1).mean() * 100

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.25, 1.0]})

# Panel A: Grouped bars 05 vs 06
x = np.arange(len(bio_cols))
w = 0.36
b1 = ax1.bar(x - w / 2, miss_05, width=w, color="#1f77b4",
             label=f"Bảng 05 — Nội bộ ({any_miss_05:.1f}% ca thiếu ≥1 biến)")
b2 = ax1.bar(x + w / 2, miss_06, width=w, color="#d62728",
             label=f"Bảng 06 — Ngoại viện ({any_miss_06:.1f}% ca thiếu ≥1 biến)")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#222222")
ax1.set_xticks(x)
ax1.set_xticklabels(bio_cols, fontsize=9.5, fontweight="medium")
ax1.set_ylim(0, 31)
ax1.set_ylabel("Tỷ lệ thiếu (%)", fontsize=10, fontweight="bold")
ax1.set_title("A. Tỷ lệ thiếu 5 biến CSF/PET: Bảng 05 vs Bảng 06", fontsize=11.2, fontweight="bold", pad=10)
ax1.legend(fontsize=8.6, frameon=True, loc="upper left")
ax1.grid(axis="x", visible=False)

# Panel B: Heatmap missing rate by DX on dev_05
heat_data = np.array([
    [dev05.loc[dev05["DX"] == d, c].isna().mean() * 100 for c in bio_cols]
    for d in ["AD", "CN", "MCI"]
])
row_labels = [f"{d}\n(n={(dev05['DX'] == d).sum()})" for d in ["AD", "CN", "MCI"]]
im = ax2.imshow(heat_data, cmap="YlOrRd", aspect="auto", vmin=10, vmax=22)
ax2.set_xticks(np.arange(len(bio_cols)))
ax2.set_xticklabels(bio_cols, fontsize=9.0, rotation=20, ha="right")
ax2.set_yticks(np.arange(len(row_labels)))
ax2.set_yticklabels(row_labels, fontsize=9.6, fontweight="bold")
ax2.grid(False)
for i in range(heat_data.shape[0]):
    for j in range(heat_data.shape[1]):
        val = heat_data[i, j]
        txt_color = "white" if val >= 17.5 else "#222222"
        ax2.text(j, i, f"{val:.2f}%", ha="center", va="center",
                 fontsize=9.0, fontweight="bold", color=txt_color)
cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label("Tỷ lệ thiếu (%)", fontsize=9)
ax2.set_title("B. Tỷ lệ thiếu theo DX trên dev_05 (n = 1.740)", fontsize=11.2, fontweight="bold", pad=10)

fig.suptitle("Phần 2 — Phân tích dữ liệu thiếu CSF/PET trên tập nội bộ (05) và ngoại viện (06)",
             fontsize=12.8, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT_P2 / "01_missingness_05_vs_06.png", dpi=180)
plt.close(fig)

# =====================================================================
# Chart 3: Part 3 TabPFN v3.5 Permutation Importance & 181 Errors
# =====================================================================
feat_names = [
    "Ventricles_ICV_ratio",
    "Hippocampus_ICV_ratio",
    "Entorhinal_ICV_ratio",
    "WholeBrain_ICV_ratio",
    "MidTemp_ICV_ratio",
    "AGE",
    "Fusiform_ICV_ratio",
    "PTEDUCAT",
    "PTGENDER",
][::-1]
feat_pct = [26.4, 23.6, 21.4, 6.9, 5.8, 5.2, 4.0, 3.4, 3.2][::-1]
feat_colors = ["#1f77b4" if v >= 20 else "#94a3b8" for v in feat_pct]

err_labels = [
    "MCI → CN",
    "CN → MCI",
    "AD → MCI",
    "MCI → AD",
    "CN → AD (nhảy cóc)",
    "AD → CN (nhảy cóc)",
][::-1]
err_counts = [62, 58, 29, 20, 7, 5][::-1]
err_colors = ["#d62728" if "nhảy cóc" in lbl else "#ff7f0e" for lbl in err_labels]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

# Panel A: Permutation Feature Importance
y1 = np.arange(len(feat_names))
bars1 = ax1.barh(y1, feat_pct, color=feat_colors, height=0.64, edgecolor="white")
for bar, v in zip(bars1, feat_pct):
    ax1.text(v + 0.45, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
             va="center", ha="left", fontsize=8.8, fontweight="bold", color="#222222")
ax1.set_yticks(y1)
ax1.set_yticklabels(feat_names, fontsize=9.2, fontweight="medium")
ax1.set_xlim(0, 32)
ax1.set_xlabel("Đóng góp tương đối (%)", fontsize=10, fontweight="bold")
ax1.set_title("A. Permutation Importance (Top 3 chiếm 71,4%)", fontsize=11.2, fontweight="bold", pad=10)
ax1.grid(axis="y", visible=False)

# Panel B: Breakdown of 181 errors
y2 = np.arange(len(err_labels))
bars2 = ax2.barh(y2, err_counts, color=err_colors, height=0.60, edgecolor="white")
for bar, c in zip(bars2, err_counts):
    pct = c / 181 * 100
    ax2.text(c + 1.0, bar.get_y() + bar.get_height() / 2, f"{c} ca ({pct:.1f}%)",
             va="center", ha="left", fontsize=8.8, fontweight="bold", color="#222222")
ax2.set_yticks(y2)
ax2.set_yticklabels(err_labels, fontsize=9.4, fontweight="medium")
ax2.set_xlim(0, 82)
ax2.set_xlabel("Số ca sai (trên tổng 181 / 435 ca test_01)", fontsize=10, fontweight="bold")
ax2.set_title("B. Phân bố 181 ca sai: 93,4% liền kề vs 6,6% nhảy cóc", fontsize=11.2, fontweight="bold", pad=10)
from matplotlib.patches import Patch
ax2.legend(
    handles=[
        Patch(facecolor="#ff7f0e", label="Nhầm liền kề: 169 ca (93,4%)"),
        Patch(facecolor="#d62728", label="Nhảy cóc AD ↔ CN: 12 ca (6,6%)"),
    ],
    loc="lower right", fontsize=8.6, frameon=True
)
ax2.grid(axis="y", visible=False)

fig.suptitle("Phần 3.4 — TabPFN v3.5 (OOF-Tuned) trên test_01: Đặc trưng cốt lõi & Cấu trúc lỗi",
             fontsize=12.8, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT_P3 / "03_tabpfn_feature_importance_and_errors.png", dpi=180)
plt.close(fig)

print("Generated 3 charts successfully:")
print(" -", OUT_P1 / "01_eda_dev01_story.png")
print(" -", OUT_P2 / "01_missingness_05_vs_06.png")
print(" -", OUT_P3 / "03_tabpfn_feature_importance_and_errors.png")
print(f"Summary checks: dev01={len(dev01)}, dev05={len(dev05)}, any_miss_05={any_miss_05:.2f}%, any_miss_06={any_miss_06:.2f}%")
print(f"Corrs: {list(zip([p[0] for p in corr_pairs], [round(c,4) for c in corrs]))}")
print(f"ICV Male={male_icv:.3f}M, Female={female_icv:.3f}M")
