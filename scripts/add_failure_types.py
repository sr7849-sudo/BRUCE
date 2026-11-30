import pandas as pd
from pathlib import Path

IN = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis/chemistry_all_models_failed.csv")
OUT = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis/chemistry_all_models_failed_labeled.csv")
SUMMARY = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis/chemistry_failure_type_summary.csv")

df = pd.read_csv(IN)

def classify_failure(row):
    q = str(row["question"]).lower()
    opts = str(row["options"]).lower()

    text = q + " " + opts

    if any(k in text for k in [
        "titration curve", "phase diagram", "curve", "diagram", "points correspond",
        "point will", "graph", "table above", "shown in figure"
    ]):
        return "graph_or_diagram"

    if any(k in text for k in [
        "enthalpy", "vapor pressure", "least squares", "calculate", "kj/mol",
        "mol", "ph", "concentration", "pressure"
    ]):
        return "numerical_reasoning"

    if any(k in text for k in [
        "stereoisomers", "isomer", "chiral", "chirality", "cis", "trans",
        "most stable isomer"
    ]):
        return "stereochemistry"

    if any(k in text for k in [
        "structural formula", "geometry", "bond angle", "planar",
        "dipole moment", "monosaccharide", "aldotetrose", "aldopentose",
        "ketopentose", "ketohexose", "molecular structure"
    ]):
        return "molecular_structure"

    if any(k in text for k in [
        "coulomb", "anion", "aqueous", "water molecules", "interaction"
    ]):
        return "conceptual_chemistry"

    return "other"

df["failure_type"] = df.apply(classify_failure, axis=1)

df.to_csv(OUT, index=False)

summary = (
    df["failure_type"]
    .value_counts()
    .reset_index()
    .rename(columns={"failure_type": "failure_type", "count": "count"})
)

summary.to_csv(SUMMARY, index=False)

print("Saved labeled failures:", OUT)
print("Saved summary:", SUMMARY)
print()
print(summary.to_string(index=False))