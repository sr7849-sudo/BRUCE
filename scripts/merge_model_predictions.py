import pandas as pd
from pathlib import Path

FILES = {
    "internvl": "/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/internvl25_8b_mmmuchem_validation.csv",
    "llava": "/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/llavanext_mistral7b_mmmuchem_validation.csv",
    "qwen": "/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/qwen2vl7b_mmmuchem_validation.csv",
    "molmo": "/scratch/sr7849/mmmu_chemistry_results.csv",
}

def standardize(df, model):
    # handle Molmo official extracted file
    if "example_id" in df.columns and "id" not in df.columns:
        df = df.rename(columns={"example_id": "id"})

    if "prediction_parsed" in df.columns and "prediction" not in df.columns:
        df = df.rename(columns={"prediction_parsed": "prediction"})

    if "prediction_raw" in df.columns and "raw_output" not in df.columns:
        df = df.rename(columns={"prediction_raw": "raw_output"})

    if "answer" in df.columns and "ground_truth" not in df.columns:
        df = df.rename(columns={"answer": "ground_truth"})

    df = df[df["question_type"] == "multiple-choice"].copy()

    # if Molmo file does not have question/options, create blanks
    for col in ["question", "options", "raw_output"]:
        if col not in df.columns:
            df[col] = ""

    df["correct"] = df["correct"].astype(str).str.lower().eq("true")

    keep = [
        "id",
        "question_type",
        "question",
        "options",
        "ground_truth",
        "prediction",
        "raw_output",
        "correct",
    ]

    df = df[keep].copy()

    df = df.rename(columns={
        "prediction": f"{model}_pred",
        "raw_output": f"{model}_raw",
        "correct": f"{model}_correct",
    })

    return df

dfs = {model: standardize(pd.read_csv(path), model) for model, path in FILES.items()}

merged = dfs["internvl"]

for model in ["llava", "qwen", "molmo"]:
    cols_to_merge = [
        "id",
        f"{model}_pred",
        f"{model}_raw",
        f"{model}_correct",
    ]

    # For Molmo, ground truth may still be useful but merge by id only
    merged = merged.merge(
        dfs[model][cols_to_merge],
        on="id",
        how="outer"
    )

OUT = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/merged_chemistry_predictions.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(OUT, index=False)

print("=" * 80)
print("Saved merged predictions:")
print(OUT)
print("=" * 80)
print(merged.head().to_string())