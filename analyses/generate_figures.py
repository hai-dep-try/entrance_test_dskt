"""Generate summary benchmark comparison figures into results/part4_charts/."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.configs.dataset_configs import BENCHMARKS_DIR, RESULTS_DIR


def main():
    sns.set_theme(style="whitegrid", context="notebook")
    charts_dir = RESULTS_DIR / "part4_charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=130)

    # Panel A: Part 3 CPU benchmark (if generated)
    part3_path = BENCHMARKS_DIR / "part3_cpu_summary.csv"
    if part3_path.exists():
        df3 = pd.read_csv(part3_path)
        tuned3 = df3[df3["Variant"] == "OOF-Tuned"].sort_values("Eval_Macro_F1", ascending=True)
        axes[0].barh(tuned3["Model"], tuned3["Eval_Macro_F1"], color="#4C72B0")
        axes[0].set_title("Part 3 (01_mri_summary_dx) — CPU Models (OOF-Tuned)")
        axes[0].set_xlabel("Test Macro-F1")
        axes[0].set_xlim(0, 0.70)
    else:
        axes[0].text(0.5, 0.5, "Run part3_benchmark_matrix.csv first", ha="center", va="center")
        axes[0].set_title("Part 3 CPU Benchmark")

    # Panel B: External_06 comparison (C5 20-feat vs All27 Boosted)
    ext_rows = []
    ext_tree = RESULTS_DIR / "part4_ext06_outputs" / "part4_ext06_summary.csv"
    if ext_tree.exists():
        d = pd.read_csv(ext_tree)
        d = d[(d["Domain"] == "External_06") & (d["Variant"] == "OOF-Tuned")]
        for _, r in d.iterrows():
            ext_rows.append({"Model": r["Config"], "Macro_F1": r["Macro_F1"], "Group": "20-feat Tree"})

    ext_tp = RESULTS_DIR / "part4_tabpfn_ext06_outputs" / "part4_tabpfn_ext06_summary.csv"
    if ext_tp.exists():
        d = pd.read_csv(ext_tp)
        d = d[(d["Domain"] == "External_06") & (d["Variant"] == "OOF-Tuned")]
        for _, r in d.iterrows():
            ext_rows.append({"Model": r["Config"], "Macro_F1": r["Macro_F1"], "Group": "20-feat TabPFN"})

    ext_boost = RESULTS_DIR / "part4_ext06_outputs" / "part4_ext06_catboost_boosted_summary.csv"
    if ext_boost.exists():
        d = pd.read_csv(ext_boost)
        d = d[d["Domain"] == "External_06"]
        for _, r in d.iterrows():
            ext_rows.append({"Model": r["Model"], "Macro_F1": r["Macro_F1"], "Group": "All27 Boosted"})

    ext_df = pd.DataFrame(ext_rows).sort_values("Macro_F1", ascending=True)
    palette = {"20-feat Tree": "#55A868", "20-feat TabPFN": "#C44E52", "All27 Boosted": "#8172B3"}
    colors = [palette[g] for g in ext_df["Group"]]
    axes[1].barh(ext_df["Model"], ext_df["Macro_F1"], color=colors)
    axes[1].set_title("Part 4 External Validation (06_external_hospital)")
    axes[1].set_xlabel("External_06 Macro-F1")
    axes[1].set_xlim(0.45, 0.62)

    plt.tight_layout()
    out_fig = charts_dir / "summary_benchmark_overview.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {out_fig}")


if __name__ == "__main__":
    main()
