"""Sweep runner modeled after LeoGrin/tabular-benchmark launch_benchmarks.py."""

import argparse
from pathlib import Path
import pandas as pd

from src.configs.dataset_configs import BENCHMARKS_DIR, SEED
from src.run_experiment import run_single_experiment


def run_sweep(sweep_csv: Path, out_csv: Path, seed: int = SEED) -> pd.DataFrame:
    """Execute all benchmark configurations listed in sweep_csv and save summary CSV."""
    sweep_df = pd.read_csv(sweep_csv, dtype={"dataset": str})
    all_rows = []
    for _, row in sweep_df.iterrows():
        eval_ext = str(row.get("eval_external", "false")).strip().lower() == "true"
        rows = run_single_experiment(
            dataset=str(row["dataset"]).strip(),
            features=str(row["features"]).strip(),
            model_name=str(row["model"]).strip(),
            folds=int(row.get("folds", 5)),
            eval_external=eval_ext,
            seed=seed,
        )
        all_rows.extend(rows)

    out_df = pd.DataFrame(all_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"Saved sweep summary ({len(out_df)} rows) -> {out_csv}")
    return out_df


def main():
    parser = argparse.ArgumentParser(description="Run a benchmark sweep CSV.")
    parser.add_argument(
        "--sweep",
        type=Path,
        default=Path(__file__).resolve().parent / "sweeps" / "part3_benchmark_matrix.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=BENCHMARKS_DIR / "part3_cpu_summary.csv",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    out_df = run_sweep(args.sweep, args.out, seed=args.seed)
    cols = ["Dataset", "Features", "Model", "Variant", "CV_OOF_Macro_F1", "Eval_Macro_F1", "Eval_MAUC", "Eval_BCA", "Severe_AD_CN"]
    print(out_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
