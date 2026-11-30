from pathlib import Path
import pandas as pd

inp = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/mathvista_robustness_flip_taxonomy.csv")
out_dir = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(inp)

summary = (
    df.groupby(["model", "perturbation", "failure_type"])
    .size()
    .reset_index(name="count")
)

summary["total_flips"] = summary.groupby(["model", "perturbation"])["count"].transform("sum")
summary["percentage"] = summary["count"] / summary["total_flips"] * 100

summary_out = out_dir / "mathvista_robustness_flip_taxonomy_summary.csv"
summary.to_csv(summary_out, index=False)

top = (
    summary.sort_values(["model", "perturbation", "count"], ascending=[True, True, False])
    .groupby(["model", "perturbation"])
    .head(1)
    .reset_index(drop=True)
)

top_out = out_dir / "mathvista_robustness_flip_top_failure.csv"
top.to_csv(top_out, index=False)

print("=" * 80)
print("Saved:", summary_out)
print("Saved:", top_out)
print("=" * 80)
print("\nFull summary:")
print(summary)
print("\nTop induced failure per perturbation:")
print(top)