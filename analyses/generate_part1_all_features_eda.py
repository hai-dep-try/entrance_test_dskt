"""Generate comprehensive EDA feature-vs-DX charts strictly on dev split (n=1,740).

Outputs:
1. results/part1_eda_charts/02_eda_dev01_all_features.png (3x3: all 9 features of 01_mri_summary_dx.csv)
2. results/part1_eda_charts/03_eda_dev04_multimodal_features.png (2x4: 8 key new features of 04_multimodal_complete.csv)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.configs.dataset_configs import RESULTS_DIR
from src.data.loader import load_dataset

OUT_DIR = Path("results/part1_eda_charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

splits = pd.read_csv(RESULTS_DIR / "splits/synth_id_splits.csv")
dev_ids = set(splits.loc[splits["split"] == "dev", "SYNTH_ID"])

df1 = load_dataset("01")
df4 = load_dataset("04")
dev1 = df1[df1["SYNTH_ID"].isin(dev_ids)].copy()
dev4 = df4[df4["SYNTH_ID"].isin(dev_ids)].copy()
assert len(dev1) == 1740 and len(dev4) == 1740

ORDER = ["CN", "MCI", "AD"]
COLORS = ["#2ca02c", "#ff9f40", "#d62728"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})


def plot_violin_panel(ax, df, col, title, ylabel="", scale=1.0):
    data = [df.loc[df["DX"] == c, col].dropna().to_numpy() * scale for c in ORDER]
    parts = ax.violinplot(data, positions=[0, 1, 2], showmeans=False, showmedians=False, showextrema=False, widths=0.72)
    for body, color in zip(parts["bodies"], COLORS):
        body.set_facecolor(color)
        body.set_edgecolor("#374151")
        body.set_linewidth(0.7)
        body.set_alpha(0.58)

    bp = ax.boxplot(
        data, positions=[0, 1, 2], widths=0.22, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111827", linewidth=1.6),
        whiskerprops=dict(color="#374151", linewidth=0.9),
        capprops=dict(color="#374151", linewidth=0.9),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor("#374151")
        patch.set_alpha(0.92)
        patch.set_linewidth(0.8)

    means = [float(np.mean(d)) for d in data]
    ax.plot([0, 1, 2], means, color="#1d4ed8", linestyle=":", marker="o", markersize=4.6, linewidth=1.4, label="TB lớp")

    # Compute simple separation indicator |mean_AD - mean_CN| / pooled_std
    s_cn, s_ad = float(np.std(data[0], ddof=1)), float(np.std(data[2], ddof=1))
    pooled = np.sqrt(0.5 * (s_cn ** 2 + s_ad ** 2))
    sep = abs(means[2] - means[0]) / pooled if pooled > 0 else 0.0

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(ORDER, fontsize=9.0, fontweight="bold")
    ax.set_title(f"{title}\n(|ΔAD-CN|/std = {sep:.2f})", fontsize=9.3, fontweight="bold", pad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.4)
    ax.grid(axis="x", visible=False)


def plot_stacked_cat_panel(ax, df, col, categories, cat_labels, cat_colors, title):
    bottoms = np.zeros(len(ORDER))
    x = np.arange(len(ORDER))
    for cat, lbl, clr in zip(categories, cat_labels, cat_colors):
        vals = []
        for dx in ORDER:
            sub = df.loc[df["DX"] == dx, col]
            vals.append(float((sub == cat).mean() * 100.0))
        vals = np.array(vals)
        bars = ax.bar(x, vals, width=0.58, bottom=bottoms, color=clr, edgecolor="white", label=lbl, alpha=0.90)
        for bar, b, v in zip(bars, bottoms, vals):
            if v >= 9.0:
                ax.text(bar.get_x() + bar.get_width() / 2, b + v / 2, f"{v:.1f}%",
                        ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")
        bottoms += vals
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Tỷ lệ (%)", fontsize=8.4)
    ax.set_title(title, fontsize=9.3, fontweight="bold", pad=6)
    ax.legend(fontsize=7.2, loc="upper center", ncol=len(categories), frameon=False, bbox_to_anchor=(0.5, 1.01))
    ax.grid(axis="x", visible=False)


# ------------------------------------------------------------------
# Figure 1: All 9 features on dev_01 (3x3 grid)
# ------------------------------------------------------------------
fig1, axes1 = plt.subplots(3, 3, figsize=(13.6, 10.2))
specs_01 = [
    ("Hippocampus_ICV_ratio", "Hippocampus / ICV", "×10⁻³", 1e3),
    ("Ventricles_ICV_ratio", "Ventricles / ICV", "×10⁻²", 1e2),
    ("Entorhinal_ICV_ratio", "Entorhinal / ICV", "×10⁻³", 1e3),
    ("WholeBrain_ICV_ratio", "WholeBrain / ICV", "×10⁻¹", 1e1),
    ("Fusiform_ICV_ratio", "Fusiform / ICV", "×10⁻²", 1e2),
    ("MidTemp_ICV_ratio", "MidTemp / ICV", "×10⁻²", 1e2),
    ("AGE", "Tuổi (AGE)", "Năm", 1.0),
    ("PTEDUCAT", "Học vấn (PTEDUCAT)", "Năm", 1.0),
]
for ax, (col, title, yl, sc) in zip(axes1.ravel()[:8], specs_01):
    plot_violin_panel(ax, dev1, col, title, yl, sc)

plot_stacked_cat_panel(
    axes1.ravel()[8], dev1, "PTGENDER",
    ["Female", "Male"], ["Nữ", "Nam"], ["#ec4899", "#2563eb"],
    "Giới tính (PTGENDER)",
)

fig1.suptitle(
    "Phân bố toàn bộ 9 đặc trưng Bảng 01 theo nhãn DX (tập phát triển dev_01, n = 1.740)",
    fontsize=12.6, fontweight="bold", y=0.985,
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
p1 = OUT_DIR / "02_eda_dev01_all_features.png"
fig1.savefig(p1, dpi=180)
plt.close(fig1)
print(f"Saved -> {p1}")

# ------------------------------------------------------------------
# Figure 2: 8 key new multimodal features on dev_04 (2x4 grid)
# ------------------------------------------------------------------
fig2, axes2 = plt.subplots(2, 4, figsize=(15.2, 7.2))
specs_04 = [
    ("ABETA", "ABETA (CSF)", "pg/mL", 1.0),
    ("TAU", "TAU (CSF)", "pg/mL", 1.0),
    ("PTAU", "PTAU (CSF)", "pg/mL", 1.0),
    ("AMYLOID_PET", "AMYLOID_PET", "SUVR", 1.0),
    ("FDG", "FDG (PET)", "SUVR", 1.0),
    ("Bilateral_Default_mean", "Bilateral_Default_mean", "mm", 1.0),
    ("Default_asymmetry", "Default_asymmetry", "Chỉ số", 1.0),
]
plot_stacked_cat_panel(
    axes2.ravel()[0], dev4, "APOE4",
    [0, 1, 2], ["0 alen", "1 alen", "2 alen"], ["#64748b", "#f59e0b", "#dc2626"],
    "Gen APOE4 (số alen ε4)",
)
for ax, (col, title, yl, sc) in zip(axes2.ravel()[1:], specs_04):
    plot_violin_panel(ax, dev4, col, title, yl, sc)

fig2.suptitle(
    "Phân bố 8 đặc trưng đa phương thức mới trên Bảng 04 theo nhãn DX (dev_04, n = 1.740)",
    fontsize=12.6, fontweight="bold", y=0.985,
)
plt.tight_layout(rect=[0, 0, 1, 0.945])
p2 = OUT_DIR / "03_eda_dev04_multimodal_features.png"
fig2.savefig(p2, dpi=180)
plt.close(fig2)
print(f"Saved -> {p2}")

# Print ranked separation metric across all numeric features of 01 & 04
print("\nFeature separation |mean_AD - mean_CN| / pooled_std on dev (n=1,740):")
sep_rows = []
for src_name, d, cols in [
    ("01", dev1, [s[0] for s in specs_01]),
    ("04", dev4, [s[0] for s in specs_04]),
]:
    for col in cols:
        a = d.loc[d["DX"] == "AD", col].dropna().to_numpy()
        c = d.loc[d["DX"] == "CN", col].dropna().to_numpy()
        pooled = np.sqrt(0.5 * (np.std(a, ddof=1) ** 2 + np.std(c, ddof=1) ** 2))
        sep = abs(np.mean(a) - np.mean(c)) / pooled
        sep_rows.append((src_name, col, round(float(np.mean(c)), 4), round(float(np.mean(a)), 4), round(float(sep), 3)))
for r in sorted(sep_rows, key=lambda x: -x[4]):
    print(f"  [{r[0]}] {r[1]:24s} | mean_CN={r[2]:8.4f} | mean_AD={r[3]:8.4f} | sep={r[4]:.3f}")
