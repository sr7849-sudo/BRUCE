import pandas as pd
from pathlib import Path

IN = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/merged_chemistry_predictions.csv")
OUT = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis/all_chemistry_mcq_labeled.csv")
SUMMARY = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis/all_chemistry_failure_taxonomy_summary.csv")

df = pd.read_csv(IN)

df = df[df["id"].astype(str).str.startswith("validation_Chemistry_")].copy()
df = df.dropna(subset=["ground_truth"]).copy()
df = df.drop_duplicates(subset=["id"])

models = ["internvl", "llava", "qwen", "molmo"]

for m in models:
    df[f"{m}_correct"] = df[f"{m}_correct"].astype(str).str.lower().eq("true")

df["num_models_correct"] = df[[f"{m}_correct" for m in models]].sum(axis=1)

def classify(row):
    text = (str(row.get("question", "")) + " " + str(row.get("options", ""))).lower()

    if any(k in text for k in [
        "titration curve", "phase diagram", "curve", "diagram",
        "graph", "table", "points correspond", "point will"
    ]):
        return "graph_or_diagram"

    if any(k in text for k in [
        "enthalpy", "vapor pressure", "least squares", "calculate",
        "kj/mol", "ph", "concentration", "pressure", "rate", "moles"
    ]):
        return "numerical_reasoning"

    if any(k in text for k in [
        "stereoisomer", "stereoisomers", "isomer", "chiral",
        "chirality", "cis", "trans", "newmann", "configuration"
    ]):
        return "stereochemistry"

    if any(k in text for k in [
        "structural formula", "geometry", "bond angle", "planar",
        "dipole moment", "monosaccharide", "aldotetrose",
        "aldopentose", "ketopentose", "ketohexose",
        "lewis structure", "molecular"
    ]):
        return "molecular_structure"

    if any(k in text for k in [
        "coulomb", "anion", "aqueous", "water molecules",
        "interaction", "acid", "base", "equilibrium"
    ]):
        return "conceptual_chemistry"

    return "other"

df["failure_type"] = df.apply(classify, axis=1)

df.to_csv(OUT, index=False)

summary = (
    df.groupby("failure_type")
    .agg(
        total_questions=("id", "count"),
        avg_models_correct=("num_models_correct", "mean"),
        all_models_failed=("num_models_correct", lambda x: int((x == 0).sum())),
    )
    .reset_index()
)

summary.to_csv(SUMMARY, index=False)

print("Saved labeled full Chemistry MCQ file:", OUT)
print("Saved taxonomy summary:", SUMMARY)
print()
print(summary.to_string(index=False))