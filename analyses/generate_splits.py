"""Generate deterministic SYNTH_ID train/test and CV fold assignments (SEED=42)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.configs.dataset_configs import SEED, SPLITS_DIR
from src.data.loader import build_splits_table, load_dataset


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    splits_df = build_splits_table(seed=SEED)

    dev_df = splits_df[splits_df["split"] == "dev"]
    test_df = splits_df[splits_df["split"] == "test"]
    assert len(dev_df) == 1740, f"Expected 1740 dev rows, got {len(dev_df)}"
    assert len(test_df) == 435, f"Expected 435 test rows, got {len(test_df)}"
    assert len(set(dev_df["SYNTH_ID"]) & set(test_df["SYNTH_ID"])) == 0

    df_06 = load_dataset("06")
    assert len(set(splits_df["SYNTH_ID"]) & set(df_06["SYNTH_ID"])) == 0

    out_path = SPLITS_DIR / "synth_id_splits.csv"
    splits_df.to_csv(out_path, index=False)

    print(f"Saved {out_path} ({len(splits_df)} rows, SEED={SEED})")
    print("dev_01 counts :", dev_df["DX"].value_counts().to_dict())
    print("test_01 counts:", test_df["DX"].value_counts().to_dict())


if __name__ == "__main__":
    main()
