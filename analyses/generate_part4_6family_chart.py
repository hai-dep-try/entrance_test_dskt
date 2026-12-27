"""Plot Part 4.1 C1-C5 ablation for 6 model families vs Baseline LR."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CPU_CSV = Path("results/part4_charts/part4_ablation_6families_summary.csv")
REALMLP_CSV = Path("results/part4_gpu_outputs/part4_realmlp_ablation_summary.csv")
OUT_PNG = Path("results/part4_charts/01_part4_6families_ablation_vs_lr.png")

cpu_df = pd.read_csv(CPU_CSV)
rmlp_df = pd.read_csv(REALMLP_CSV)
configs = ["C1", "C2a", "C2b", "C3", "C4", "C5"]
rmlp_cfg_map = {
    "C1": "C1_MRI_Baseline",
    "C2a": "C2a_Cortical_30",
    "C2b": "C2b_Cortical_Full",
    "C3": "C3_MRI_APOE_Default",
    "C4": "C4_Multimodal_Complete",
    "C5": "C5_Multimodal_Missing",
}
cfg_labels = [
    "C1\nMRI (9)",
    "C2a\nVỏ não (33)",
    "C2b\nVỏ não (243)",
    "C3\n+APOE (15)",
    "C4\nĐủ CSF/PET (20)",
    "C5\nThiếu CSF/PET (20)",
]

def get_cpu(model, metric, variant="OOF-Tuned"):
    out = []
    for c in configs:
        sub = cpu_df[(cpu_df["Config"] == c) & (cpu_df["Model"] == model) & (cpu_df["Variant"] == variant)]
        out.append(float(sub[metric].iloc[0]))
    return out

def get_rmlp(metric, variant="OOF-Tuned"):
    out = []
    for c in configs:
        sub = rmlp_df[(rmlp_df["Config"] == rmlp_cfg_map[c]) & (rmlp_df["Variant"] == variant)]
        out.append(float(sub[metric].iloc[0]))
    return out

# Existing recorded OOF-Tuned metrics for TabPFN v3.5 and ET_tuned from report Table 4.1
et_f1   = [0.5136, 0.4248, 0.5471, 0.5260, 0.6030, 0.6046]
et_mauc = [0.7137, 0.6381, 0.7521, 0.7429, 0.7942, 0.7860]

tp_f1   = [0.5743, 0.4545, np.nan, 0.5436, 0.6187, 0.6088]
tp_mauc = [0.7351, 0.6605, np.nan, 0.7625, 0.8185, 0.8110]

series = [
    ("Baseline LR (Mốc gốc)",  get_cpu("Baseline_LR", "Macro_F1"),   get_cpu("Baseline_LR", "MAUC"),   "#111827", "--", "s", 2.4),
    ("TabPFN v3.5 (TFM)",      tp_f1,                                tp_mauc,                            "#1f77b4", "-",  "o", 2.2),
    ("GLM+XGB (GLM+Boost)",    get_cpu("GLM+XGB", "Macro_F1"),       get_cpu("GLM+XGB", "MAUC"),       "#d62728", "-",  "^", 2.0),
    ("Spline_LogReg",          get_cpu("Spline_LogReg", "Macro_F1"), get_cpu("Spline_LogReg", "MAUC"), "#9467bd", "-",  "D", 1.8),
    ("ET_tuned (Cây)",         et_f1,                                et_mauc,                            "#ff7f0e", "-",  "v", 1.8),
    ("RealMLP_TD (GPU NN)",    get_rmlp("Macro_F1"),                 get_rmlp("MAUC"),                 "#059669", "-",  "P", 2.1),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.5))
x = np.arange(len(configs))

for name, f1s, maucs, color, ls, marker, lw in series:
    ax1.plot(x, f1s, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6.5, label=name)
    ax2.plot(x, maucs, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6.5, label=name)

# Highlight top winners across C2b, C4, C5
ax1.annotate("GLM+XGB: 0.651\nRealMLP_TD: 0.650\nLR: 0.644", xy=(2, 0.6513), xytext=(1.32, 0.672),
             fontsize=7.3, fontweight="bold", color="#065f46",
             arrowprops=dict(arrowstyle="->", color="#065f46", lw=0.9))
ax1.annotate("TabPFN: 0.619", xy=(4, 0.6187), xytext=(3.58, 0.657),
             fontsize=7.4, fontweight="bold", color="#1d4ed8",
             arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.9))
ax1.annotate("RealMLP: 0.621\nLR: 0.620", xy=(5, 0.6210), xytext=(4.45, 0.665),
             fontsize=7.3, fontweight="bold", color="#059669",
             arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9))
ax2.annotate("RealMLP_TD:\n0.834 (Đỉnh)", xy=(2, 0.8338), xytext=(1.35, 0.840),
             fontsize=7.3, fontweight="bold", color="#059669",
             arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9))

ax1.set_xticks(x); ax1.set_xticklabels(cfg_labels, fontsize=8.4)
ax1.set_ylim(0.38, 0.725)
ax1.set_ylabel("Test Macro-F1 (OOF-Tuned)", fontsize=10, fontweight="bold")
ax1.set_title("A. Test Macro-F1 qua 6 cấu hình (C1 → C5)", fontsize=11.0, fontweight="bold", pad=10)
ax1.legend(fontsize=7.7, loc="lower right", frameon=True, ncol=2)

ax2.set_xticks(x); ax2.set_xticklabels(cfg_labels, fontsize=8.4)
ax2.set_ylim(0.61, 0.865)
ax2.set_ylabel("Test MAUC", fontsize=10, fontweight="bold")
ax2.set_title("B. Test MAUC qua 6 cấu hình (C1 → C5)", fontsize=11.0, fontweight="bold", pad=10)
ax2.legend(fontsize=7.7, loc="lower right", frameon=True, ncol=2)

fig.suptitle("Phần 4.1 — Ablation đa phương thức: 6 họ mô hình đối chứng với Baseline LR (test_01, n = 435)",
             fontsize=12.4, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.935])
fig.savefig(OUT_PNG, dpi=180)
plt.close(fig)
print(f"Saved -> {OUT_PNG}")
