import pandas as pd
from pathlib import Path

OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/scienceqa")
ANALYSIS_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis")
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "InternVL2.5-8B": OUT_DIR / "internvl_scienceqa_chemistry.csv",
    "GPT-4.1": OUT_DIR / "openai_gpt41_scienceqa_chemistry.csv",
    "LLaVA-NeXT": OUT_DIR / "llava_scienceqa_chemistry.csv",
}

summary_rows = []

for model, path in FILES.items():
    df = pd.read_csv(path)
    df["correct"] = df["correct"].astype(str).str.lower().eq("true")

    correct = int(df["correct"].sum())
    total = len(df)
    acc = correct / total if total else 0.0

    summary_rows.append({
        "model": model,
        "correct": correct,
        "total": total,
        "accuracy": acc,
        "accuracy_percent": acc * 100,
    })

summary = pd.DataFrame(summary_rows).sort_values("accuracy", ascending=False)
summary.to_csv(ANALYSIS_DIR / "scienceqa_chemistry_model_summary.csv", index=False)

print("\nScienceQA Chemistry Model Summary")
print(summary.to_string(index=False))


# ============================================================
# MERGE MODEL PREDICTIONS
# ============================================================

dfs = {}

for model, path in FILES.items():
    df = pd.read_csv(path)
    df["correct"] = df["correct"].astype(str).str.lower().eq("true")

    short = (
        model.lower()
        .replace(".", "")
        .replace("-", "_")
        .replace(" ", "_")
    )

    df = df.rename(columns={
        "prediction": f"{short}_pred",
        "raw_output": f"{short}_raw",
        "correct": f"{short}_correct",
    })

    keep = [
        "question",
        "ground_truth",
        f"{short}_pred",
        f"{short}_raw",
        f"{short}_correct",
    ]

    dfs[short] = df[keep]

merged = dfs["internvl25_8b"]

for key in ["gpt_41", "llava_next"]:
    merged = merged.merge(
        dfs[key],
        on=["question", "ground_truth"],
        how="outer"
    )

model_keys = ["internvl25_8b", "gpt_41", "llava_next"]

merged["num_models_correct"] = merged[
    [f"{m}_correct" for m in model_keys]
].sum(axis=1)

merged["all_failed"] = merged["num_models_correct"] == 0
merged["all_correct"] = merged["num_models_correct"] == len(model_keys)

merged.to_csv(ANALYSIS_DIR / "scienceqa_chemistry_merged_predictions.csv", index=False)

agreement = (
    merged["num_models_correct"]
    .value_counts()
    .sort_index()
    .reset_index()
)

agreement.columns = ["num_models_correct", "num_questions"]
agreement.to_csv(ANALYSIS_DIR / "scienceqa_chemistry_agreement_summary.csv", index=False)

print("\nScienceQA Agreement Summary")
print(agreement.to_string(index=False))

print("\nAll models failed:", int(merged["all_failed"].sum()))
print("All models correct:", int(merged["all_correct"].sum()))