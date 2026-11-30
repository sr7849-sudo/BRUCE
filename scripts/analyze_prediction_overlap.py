import pandas as pd
from pathlib import Path

IN = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/merged_chemistry_predictions.csv")
OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(IN)

df = df[df["id"].astype(str).str.startswith("validation_Chemistry_")].copy()
df = df.drop_duplicates(subset=["id"])
df = df.dropna(subset=["ground_truth"]).copy()

models = ["internvl", "llava", "qwen", "molmo"]

for m in models:
    df[f"{m}_correct"] = df[f"{m}_correct"].astype(str).str.lower().eq("true")

df["num_models_correct"] = df[[f"{m}_correct" for m in models]].sum(axis=1)

df["all_failed"] = df["num_models_correct"] == 0
df["all_correct"] = df["num_models_correct"] == len(models)
df["only_internvl_correct"] = (
    df["internvl_correct"]
    & ~df["llava_correct"]
    & ~df["qwen_correct"]
    & ~df["molmo_correct"]
)

df["only_llava_correct"] = (
    df["llava_correct"]
    & ~df["internvl_correct"]
    & ~df["qwen_correct"]
    & ~df["molmo_correct"]
)

df.to_csv(OUT_DIR / "merged_chemistry_predictions_with_overlap.csv", index=False)

df[df["all_failed"]].to_csv(OUT_DIR / "chemistry_all_models_failed.csv", index=False)
df[df["all_correct"]].to_csv(OUT_DIR / "chemistry_all_models_correct.csv", index=False)
df[df["only_internvl_correct"]].to_csv(OUT_DIR / "chemistry_only_internvl_correct.csv", index=False)
df[df["only_llava_correct"]].to_csv(OUT_DIR / "chemistry_only_llava_correct.csv", index=False)

print("=" * 80)
print("Total MCQ questions:", len(df))
print("All models failed:", int(df["all_failed"].sum()))
print("All models correct:", int(df["all_correct"].sum()))
print("Only InternVL correct:", int(df["only_internvl_correct"].sum()))
print("Only LLaVA correct:", int(df["only_llava_correct"].sum()))
print()
print("Distribution by number of models correct:")
print(df["num_models_correct"].value_counts().sort_index())
print("=" * 80)

print("\nAll-failed IDs:")
print(df.loc[df["all_failed"], ["id", "ground_truth", "internvl_pred", "llava_pred", "qwen_pred", "molmo_pred"]].to_string(index=False))

print("\nOnly-InternVL-correct IDs:")
print(df.loc[df["only_internvl_correct"], ["id", "ground_truth", "internvl_pred", "llava_pred", "qwen_pred", "molmo_pred"]].to_string(index=False))