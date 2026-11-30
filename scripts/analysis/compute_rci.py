from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics")
OUT = BASE / "rci_summary.csv"

LAMBDA_ACC = 0.40
LAMBDA_CAL = 0.15
LAMBDA_ENT = 0.20
LAMBDA_FAIL = 0.25

FAILURE_WEIGHTS = {
    "visual_grounding_failure": 1.00,
    "geometric_reasoning_failure": 0.90,
    "ocr_or_visual_parsing": 0.85,
    "diagram_graph_interpretation": 0.85,
    "statistical_reasoning_failure": 0.75,
    "algebraic_reasoning_failure": 0.75,
    "logical_reasoning_failure": 0.70,
    "chemistry_concept_error": 0.70,
    "symbolic_reasoning": 0.70,
    "numerical_reasoning": 0.60,
    "arithmetic_computation_error": 0.55,
    "distractor_confusion": 0.45,
    "answer_formatting": 0.25,
    "hallucination": 1.00,
}

DATASETS = {
    "MathVista-MCQ": {
        "robustness": BASE / "mathvista_robustness_accuracy_pivot.csv",
        "failure": BASE / "mathvista_robustness_flip_taxonomy_summary.csv",
        "diversity": {
            "GPT-4.1": BASE / "gpt41_mathvista_diversity.csv",
            "InternVL2.5-8B": BASE / "internvl_mathvista_diversity.csv",
            "LLaVA-NeXT-Mistral-7B": BASE / "llava_mathvista_diversity.csv",
        },
    },
    "ScienceQA-Chemistry": {
        "robustness": BASE / "scienceqa_robustness_accuracy_pivot.csv",
        "failure": BASE / "scienceqa_robustness_flip_taxonomy_summary.csv",
        "diversity": {
            "GPT-4.1": BASE / "gpt41_scienceqa_diversity.csv",
            "InternVL2.5-8B": BASE / "internvl_scienceqa_diversity.csv",
            "LLaVA-NeXT-Mistral-7B": BASE / "llava_scienceqa_diversity.csv",
        },
    },
    "MMJEE-Chemistry-MCQ": {
        "robustness": BASE / "mmjee_robustness_accuracy_pivot.csv",
        "failure": None,
        "diversity": {
            "GPT-4.1": BASE / "gpt41_mmjee_diversity.csv",
            "InternVL2.5-8B": BASE / "internvl_mmjee_diversity.csv",
            "LLaVA-NeXT-Mistral-7B": BASE / "llava_mmjee_diversity.csv",
        },
    },
}

PERTURBS = ["blur", "low_contrast", "crop", "rotate"]


def read_entropy(path):
    if path is None or not Path(path).exists():
        return np.nan
    df = pd.read_csv(path)
    if "normalized_entropy" in df.columns:
        return float(df["normalized_entropy"].iloc[0])
    if "entropy" in df.columns:
        return float(df["entropy"].iloc[0])
    return np.nan


def failure_severity(failure_df, model, perturb):
    if failure_df is None or failure_df.empty:
        return 0.0

    sub = failure_df[
        (failure_df["model"] == model) &
        (failure_df["perturbation"] == perturb)
    ]

    if len(sub) == 0:
        return 0.0

    score = 0.0
    for _, r in sub.iterrows():
        ft = r["failure_type"]
        pct = float(r["percentage"]) / 100.0
        score += FAILURE_WEIGHTS.get(ft, 0.5) * pct

    return score


def calibration_degradation(dataset, model, perturb):
    # Currently conservative: only include if you explicitly compute perturbed ECE later.
    # Return 0 so RCI can still be computed consistently for all models.
    return 0.0


rows = []

for dataset_name, cfg in DATASETS.items():
    if not cfg["robustness"].exists():
        print(f"Missing robustness pivot: {cfg['robustness']}")
        continue

    rob = pd.read_csv(cfg["robustness"])

    fail_df = None
    if cfg["failure"] is not None and Path(cfg["failure"]).exists():
        fail_df = pd.read_csv(cfg["failure"])

    for _, r in rob.iterrows():
        model = r["model"]
        clean_acc = float(r["clean"])

        clean_entropy = read_entropy(cfg["diversity"].get(model))

        for pert in PERTURBS:
            if pert not in rob.columns:
                continue

            pert_acc = float(r[pert])

            d_acc = 0.0
            if clean_acc > 0:
                d_acc = max(0.0, 1.0 - (pert_acc / clean_acc))

            d_cal = calibration_degradation(dataset_name, model, pert)

            # If perturbed entropy not available, use 0 for now.
            # Later you can compute perturbation-specific diversity and replace this.
            d_ent = 0.0

            d_fail = failure_severity(fail_df, model, pert)

            rci = (
                LAMBDA_ACC * d_acc +
                LAMBDA_CAL * d_cal +
                LAMBDA_ENT * d_ent +
                LAMBDA_FAIL * d_fail
            )

            rows.append({
                "dataset": dataset_name,
                "model": model,
                "perturbation": pert,
                "clean_accuracy_percent": clean_acc,
                "perturbed_accuracy_percent": pert_acc,
                "D_acc": d_acc,
                "D_cal": d_cal,
                "D_ent": d_ent,
                "D_fail": d_fail,
                "RCI": rci,
                "lambda_acc": LAMBDA_ACC,
                "lambda_cal": LAMBDA_CAL,
                "lambda_ent": LAMBDA_ENT,
                "lambda_fail": LAMBDA_FAIL,
            })

out_df = pd.DataFrame(rows)
out_df.to_csv(OUT, index=False)

print("=" * 80)
print(f"Saved: {OUT}")
print("=" * 80)

print(out_df.sort_values("RCI", ascending=False).head(30))

summary = (
    out_df.groupby(["dataset", "model"])["RCI"]
    .mean()
    .reset_index()
    .sort_values(["dataset", "RCI"], ascending=[True, False])
)

summary_out = BASE / "rci_model_dataset_summary.csv"
summary.to_csv(summary_out, index=False)

print("\nModel-dataset RCI summary:")
print(summary)
print(f"\nSaved: {summary_out}")