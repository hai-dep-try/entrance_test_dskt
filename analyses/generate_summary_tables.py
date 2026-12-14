"""Aggregate Part 3, Part 4 Ablation, and External-06 benchmark tables into results/benchmarks/."""

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.configs.dataset_configs import BENCHMARKS_DIR, RESULTS_DIR


def main():
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    frames = []

    cb_path = RESULTS_DIR / "part4_catboost_outputs" / "part4_catboost_ablation_summary_with_c2b.csv"
    if cb_path.exists():
        df = pd.read_csv(cb_path)
        df["Source"] = "Part4_Ablation_CatBoost"
        df["Model"] = "CatBoost_tuned"
        frames.append(df)

    et_path = RESULTS_DIR / "part4_et_outputs" / "part4_et_ablation_summary.csv"
    if et_path.exists():
        df = pd.read_csv(et_path)
        df["Source"] = "Part4_Ablation_ET"
        df["Model"] = "ET_tuned"
        frames.append(df)

    ext_tree = RESULTS_DIR / "part4_ext06_outputs" / "part4_ext06_summary.csv"
    if ext_tree.exists():
        df = pd.read_csv(ext_tree)
        df["Source"] = "Part4_Ext06_Trees"
        frames.append(df)

    ext_tp = RESULTS_DIR / "part4_tabpfn_ext06_outputs" / "part4_tabpfn_ext06_summary.csv"
    if ext_tp.exists():
        df = pd.read_csv(ext_tp)
        df["Source"] = "Part4_Ext06_TabPFN"
        frames.append(df)

    ext_opt = RESULTS_DIR / "part4_ext06_outputs" / "part4_ext06_optuna_summary.csv"
    if ext_opt.exists():
        df = pd.read_csv(ext_opt)
        df["Source"] = "Part4_Ext06_Optuna"
        frames.append(df)

    ext_boost = RESULTS_DIR / "part4_ext06_outputs" / "part4_ext06_catboost_boosted_summary.csv"
    if ext_boost.exists():
        df = pd.read_csv(ext_boost)
        df["Source"] = "Part4_Ext06_All27_Boosted"
        frames.append(df)

    part3_cpu = BENCHMARKS_DIR / "part3_cpu_summary.csv"
    if part3_cpu.exists():
        df = pd.read_csv(part3_cpu)
        df["Source"] = "Part3_CPU_Benchmark"
        frames.append(df)

    if not frames:
        raise RuntimeError("No result CSVs found in results/ to summarize.")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    out_path = BENCHMARKS_DIR / "combined_summary_report.csv"
    combined.to_csv(out_path, index=False)
    print(f"Combined {len(frames)} result tables ({len(combined)} rows) -> {out_path}")


if __name__ == "__main__":
    main()
