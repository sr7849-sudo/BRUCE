import pandas as pd
from pathlib import Path

PERTURB_ORDER = ["clean", "blur", "low_contrast", "crop", "rotate"]

base = Path("/scratch/sr7849/vlm_chem_eval/outputs/robustness")
out_dir = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics")
out_dir.mkdir(parents=True, exist_ok=True)

files = sorted(base.glob("*_mmjee_*_summary.csv"))

if not files:
    raise FileNotFoundError("No MMJEE robustness summary files found.")

dfs = []

for f in files:
    df = pd.read_csv(f)

    if "accuracy_percent" not in df.columns:
        df["accuracy_percent"] = df["accuracy"] * 100

    if "dataset" not in df.columns:
        df["dataset"] = "MMJEE-Chemistry-MCQ"

    if "perturbation" not in df.columns:
        name = f.stem
        for p in PERTURB_ORDER:
            if p in name:
                df["perturbation"] = p
                break

    dfs.append(df)

df = pd.concat(dfs, ignore_index=True)

summary_out = out_dir / "mmjee_robustness_summary.csv"
df.to_csv(summary_out, index=False)

pivot = df.pivot_table(
    index="model",
    columns="perturbation",
    values="accuracy_percent",
    aggfunc="first",
).reset_index()

order = ["model"] + PERTURB_ORDER
pivot = pivot[[c for c in order if c in pivot.columns]]

pivot_out = out_dir / "mmjee_robustness_accuracy_pivot.csv"
pivot.to_csv(pivot_out, index=False)

drop = pivot.copy()

for p in ["blur", "low_contrast", "crop", "rotate"]:
    if p in drop.columns:
        drop[f"{p}_drop"] = drop["clean"] - drop[p]

drop_cols = ["model", "clean"] + [c for c in drop.columns if c.endswith("_drop")]
drop = drop[drop_cols]

drop_only_cols = [c for c in drop.columns if c.endswith("_drop")]

drop["worst_drop"] = drop[drop_only_cols].max(axis=1)
drop["most_sensitive_perturbation"] = (
    drop[drop_only_cols]
    .idxmax(axis=1)
    .str.replace("_drop", "", regex=False)
)

drop_out = out_dir / "mmjee_robustness_drop_summary.csv"
drop.to_csv(drop_out, index=False)

print("=" * 80)
print("Saved:", summary_out)
print("Saved:", pivot_out)
print("Saved:", drop_out)
print("=" * 80)
print("\nAccuracy pivot:")
print(pivot)
print("\nDrop summary:")
print(drop)