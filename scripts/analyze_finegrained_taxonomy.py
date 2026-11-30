import pandas as pd

PRED_PATH = "/scratch/sr7849/vlm_chem_eval/outputs/analysis/merged_chemistry_predictions_with_overlap.csv"
TAX_PATH = "/scratch/sr7849/vlm_chem_eval/outputs/analysis/mmmu_finegrained_taxonomy.csv"

pred = pd.read_csv(PRED_PATH)
tax = pd.read_csv(TAX_PATH)

df = pred.merge(tax, on="id")

model_cols = [
    "internvl_correct",
    "llava_correct",
    "qwen_correct",
    "molmo_correct",
]

rows = []

for cat in sorted(df["secondary_category"].unique()):

    sub = df[df["secondary_category"] == cat]

    avg_correct = sub[model_cols].mean().mean()

    rows.append({
        "secondary_category": cat,
        "num_questions": len(sub),
        "avg_model_accuracy": round(avg_correct * 100, 2),
    })

summary = pd.DataFrame(rows)

print(summary.sort_values("avg_model_accuracy"))

summary.to_csv(
    "/scratch/sr7849/vlm_chem_eval/outputs/analysis/finegrained_taxonomy_results.csv",
    index=False
)