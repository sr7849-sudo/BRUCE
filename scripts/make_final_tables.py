import pandas as pd
from pathlib import Path
from math import sqrt

OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = {
    "Molmo-7B-D": "/scratch/sr7849/mmmu_chemistry_results.csv",
    "Qwen2-VL-7B": "/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/qwen2vl7b_mmmuchem_validation.csv",
    "LLaVA-NeXT-Mistral-7B": "/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/llavanext_mistral7b_mmmuchem_validation.csv",
    "InternVL2.5-8B": "/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/internvl25_8b_mmmuchem_validation.csv",
}

def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    margin = z * sqrt((p*(1-p) + z*z/(4*n)) / n) / denom
    return center - margin, center + margin

rows = []

for model, path in files.items():
    df = pd.read_csv(path)

    if "example_id" in df.columns and "id" not in df.columns:
        df = df.rename(columns={"example_id": "id"})
    if "prediction_parsed" in df.columns and "prediction" not in df.columns:
        df = df.rename(columns={"prediction_parsed": "prediction"})
    if "answer" in df.columns and "ground_truth" not in df.columns:
        df = df.rename(columns={"answer": "ground_truth"})

    df = df[df["question_type"] == "multiple-choice"].copy()
    df = df.dropna(subset=["ground_truth"])
    df["correct"] = df["correct"].astype(str).str.lower().eq("true")

    k = int(df["correct"].sum())
    n = len(df)
    acc = k / n
    lo, hi = wilson_ci(k, n)

    rows.append({
        "model": model,
        "correct": k,
        "total": n,
        "accuracy": acc,
        "accuracy_percent": acc * 100,
        "ci95_low_percent": lo * 100,
        "ci95_high_percent": hi * 100,
    })

summary = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
summary.to_csv(OUT_DIR / "final_model_comparison_with_ci.csv", index=False)

print(summary.to_string(index=False))
print("Saved:", OUT_DIR / "final_model_comparison_with_ci.csv")