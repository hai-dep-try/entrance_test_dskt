"""Reproduce Part 3 Mann-Whitney U error verification and Part 4 E1-E5 error taxonomy."""

import sys
from pathlib import Path
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.configs.dataset_configs import RESULTS_DIR


def report_part3_tabpfn_errors():
    pred_path = RESULTS_DIR / "tabpfn_test_preds.csv"
    if not pred_path.exists():
        print(f"Missing {pred_path}, skipping Part 3 error report.")
        return

    df = pd.read_csv(pred_path)
    macro_f1 = f1_score(df["y_true"], df["y_pred"], average="macro")
    n_err = int((~df["is_correct"]).sum())
    print("=== Part 3: TabPFN v3.5 (OOF-Tuned) on test_01 ===")
    print(f"n={len(df)} | errors={n_err} ({n_err/len(df)*100:.2f}%) | Test Macro-F1={macro_f1:.4f}")

    labels = ["AD", "CN", "MCI"]
    cm = pd.DataFrame(
        confusion_matrix(df["y_true"], df["y_pred"], labels=labels),
        index=[f"true_{c}" for c in labels],
        columns=[f"pred_{c}" for c in labels],
    )
    print(cm)

    mci_ok = df[(df["y_true"] == "MCI") & (df["y_pred"] == "MCI")]
    for target_pred in ["CN", "AD"]:
        sub = df[(df["y_true"] == "MCI") & (df["y_pred"] == target_pred)]
        print(f"\nMann-Whitney U: MCI->{target_pred} (n={len(sub)}) vs MCI->MCI (n={len(mci_ok)})")
        for feat in ["Hippocampus_ICV_ratio", "Entorhinal_ICV_ratio", "Ventricles_ICV_ratio"]:
            _, pval = mannwhitneyu(sub[feat], mci_ok[feat], alternative="two-sided")
            print(f"  {feat:24s}: err_mean={sub[feat].mean():.6f} vs ok_mean={mci_ok[feat].mean():.6f} (p={pval:.2e})")


def report_part4_ext06_taxonomy():
    tax_path = RESULTS_DIR / "part4_ext06_outputs" / "ext06_3models_error_summary.csv"
    if not tax_path.exists():
        print(f"\nMissing {tax_path}, skipping Part 4 error taxonomy.")
        return
    tax_df = pd.read_csv(tax_path)
    print("\n=== Part 4: External_06 Error Taxonomy (E1-E5) ===")
    print(tax_df.to_string(index=False))


def main():
    report_part3_tabpfn_errors()
    report_part4_ext06_taxonomy()


if __name__ == "__main__":
    main()
