from pathlib import Path
import pandas as pd

BASE = Path("/scratch/sr7849/vlm_chem_eval/outputs/perturb_scaling")
OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics")

OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(BASE.glob("*_summary.csv"))

dfs = []

for f in files:
    try:
        df = pd.read_csv(f)
        dfs.append(df)
    except Exception as e:
        print("Skipping:", f, e)

all_df = pd.concat(dfs, ignore_index=True)

all_out = OUT_DIR / "perturb_scaling_summary_all.csv"
all_df.to_csv(all_out, index=False)

print("=" * 80)
print("Saved:", all_out)
print("Rows:", len(all_df))
print("=" * 80)

compact = all_df[
    [
        "model",
        "dataset",
        "perturb_type",
        "severity",
        "perturbation",
        "accuracy_percent",
    ]
].copy()

compact["severity_num"] = compact["severity"].astype(float)

compact_out = OUT_DIR / "perturb_scaling_compact.csv"
compact.to_csv(compact_out, index=False)

print("Saved:", compact_out)
print(compact.head())