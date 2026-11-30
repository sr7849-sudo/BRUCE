from pathlib import Path
import pandas as pd

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"
ADV = BASE / "outputs" / "advanced_metrics"
TRAV = ADV / "spatial_traversal"

OUT = ADV / "table4_master_summary.csv"

DATASET_MAP = {
    "mathvista": "MathVista-MCQ",
    "scienceqa": "ScienceQA-Chemistry",
    "mmjee": "MMJEE-Chemistry-MCQ",
}

MODEL_MAP = {
    "gpt41": "GPT-4.1",
    "internvl": "InternVL2.5-8B",
    "llava": "LLaVA-NeXT-Mistral-7B",
    "qwen25vl72b": "Qwen2.5-VL-72B-Instruct",
    "claude_opus47": "Claude Opus 4.7",
    "gemini35flash": "Gemini 3.5 Flash",
    "chemvlm8b": "ChemVLM-8B",
    "anthropic/claude-opus-4": "Claude Opus 4.7",
}

DROP_MODELS = {"Qwen3.7-Max"}


def normalize(df):
    df = df.copy()
    if "dataset" in df.columns:
        df["dataset"] = df["dataset"].replace(DATASET_MAP)
    if "model" in df.columns:
        df["model"] = df["model"].replace(MODEL_MAP)
        df = df[~df["model"].isin(DROP_MODELS)]
    return df


compact = normalize(pd.read_csv(ADV / "perturb_scaling_compact.csv"))
rci = normalize(pd.read_csv(ADV / "full_rci_model_dataset_summary.csv"))
entropy = normalize(pd.read_csv(ADV / "robustness_entropy_summary.csv"))
trci = normalize(pd.read_csv(TRAV / "spatial_traversal_rci.csv"))

clean_acc = (
    compact[compact["perturb_type"] == "clean"]
    .groupby(["model", "dataset"])["accuracy_percent"]
    .mean()
    .reset_index(name="clean_acc")
)

corr_acc = (
    compact[compact["perturb_type"] != "clean"]
    .groupby(["model", "dataset"])["accuracy_percent"]
    .mean()
    .reset_index(name="mean_corrupted_acc")
)

rci_use = rci[["model", "dataset", "mean_RCI", "max_RCI"]].copy()

trci_use = (
    trci[trci["severity"] > 0]
    .groupby(["model", "dataset"])
    .agg(
        mean_T_RCI=("T_RCI", "mean"),
        max_T_RCI=("T_RCI", "max"),
    )
    .reset_index()
)

worst_dir = (
    trci[trci["severity"] > 0]
    .groupby(["model", "dataset", "direction"])["T_RCI"]
    .mean()
    .reset_index()
    .sort_values(["model", "dataset", "T_RCI"], ascending=[True, True, False])
    .drop_duplicates(["model", "dataset"])
    .rename(columns={"direction": "worst_direction", "T_RCI": "worst_direction_T_RCI"})
)

entropy_use = (
    entropy[entropy["perturbation"] != "clean"]
    .groupby(["model", "dataset"])["normalized_entropy"]
    .mean()
    .reset_index(name="mean_corrupted_entropy")
)

table = clean_acc.merge(corr_acc, on=["model", "dataset"], how="outer")
table = table.merge(rci_use, on=["model", "dataset"], how="outer")
table = table.merge(trci_use, on=["model", "dataset"], how="outer")
table = table.merge(
    worst_dir[["model", "dataset", "worst_direction", "worst_direction_T_RCI"]],
    on=["model", "dataset"],
    how="outer",
)
table = table.merge(entropy_use, on=["model", "dataset"], how="outer")

for col in [
    "clean_acc",
    "mean_corrupted_acc",
    "mean_RCI",
    "max_RCI",
    "mean_T_RCI",
    "max_T_RCI",
    "worst_direction_T_RCI",
    "mean_corrupted_entropy",
]:
    if col in table.columns:
        table[col] = table[col].round(3)

table = table.sort_values(["dataset", "model"])
table.to_csv(OUT, index=False)

print("Saved:", OUT)
print(table.to_string(index=False))