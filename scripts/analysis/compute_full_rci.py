from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics")
OUT = BASE / "full_rci_summary.csv"

LAMBDA_ACC = 0.40
LAMBDA_CAL = 0.15
LAMBDA_ENT = 0.20
LAMBDA_FAIL = 0.25

PERTURBS = ["blur", "low_contrast", "crop", "rotate"]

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
        "key": "mathvista",
        "robustness": BASE / "mathvista_robustness_accuracy_pivot.csv",
        "failure": BASE / "mathvista_robustness_flip_taxonomy_summary.csv",
    },
    "ScienceQA-Chemistry": {
        "key": "scienceqa",
        "robustness": BASE / "scienceqa_robustness_accuracy_pivot.csv",
        "failure": BASE / "scienceqa_robustness_flip_taxonomy_summary.csv",
    },
    "MMJEE-Chemistry-MCQ": {
        "key": "mmjee",
        "robustness": BASE / "mmjee_robustness_accuracy_pivot.csv",
        "failure": None,
    },
}


def load_entropy_table():
    p = BASE / "robustness_entropy_summary.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def get_entropy(ent_df, dataset, model, perturbation):
    sub = ent_df[
        (ent_df["dataset"] == dataset)
        & (ent_df["model"] == model)
        & (ent_df["perturbation"] == perturbation)
    ]
    if len(sub) == 0:
        return np.nan
    return float(sub["normalized_entropy"].iloc[0])


def get_ece(dataset_key, model, perturbation):
    # GPT-only calibration currently.
    if model != "GPT-4.1":
        return np.nan

    p = BASE / f"gpt41_{dataset_key}_{perturbation}_calibration_summary.csv"
    if not p.exists():
        return np.nan

    df = pd.read_csv(p)
    return float(df["ece"].iloc[0])


def get_failure_severity(fail_df, model, perturbation):
    if fail_df is None or len(fail_df) == 0:
        return 0.0

    sub = fail_df[
        (fail_df["model"] == model)
        & (fail_df["perturbation"] == perturbation)
    ]

    if len(sub) == 0:
        return 0.0

    score = 0.0
    for _, r in sub.iterrows():
        failure_type = r["failure_type"]
        prob = float(r["percentage"]) / 100.0
        weight = FAILURE_WEIGHTS.get(failure_type, 0.5)
        score += prob * weight

    return score


def clean_positive(x):
    if pd.isna(x):
        return np.nan
    return max(0.0, float(x))


def main():
    ent_df = load_entropy_table()
    rows = []

    for dataset_name, cfg in DATASETS.items():
        robust_path = cfg["robustness"]

        if not robust_path.exists():
            print(f"Missing robustness file: {robust_path}")
            continue

        rob = pd.read_csv(robust_path)

        fail_df = None
        if cfg["failure"] is not None and Path(cfg["failure"]).exists():
            fail_df = pd.read_csv(cfg["failure"])

        for _, r in rob.iterrows():
            model = r["model"]
            clean_acc = float(r["clean"])
            clean_entropy = get_entropy(ent_df, dataset_name, model, "clean")
            clean_ece = get_ece(cfg["key"], model, "clean")

            for pert in PERTURBS:
                if pert not in r.index:
                    continue

                pert_acc = float(r[pert])
                pert_entropy = get_entropy(ent_df, dataset_name, model, pert)
                pert_ece = get_ece(cfg["key"], model, pert)

                # D_acc = 1 - A_pert/A_clean
                if clean_acc > 0:
                    d_acc_raw = 1.0 - (pert_acc / clean_acc)
                else:
                    d_acc_raw = np.nan
                d_acc = clean_positive(d_acc_raw)

                # D_ent = 1 - H_pert/H_clean
                if clean_entropy and clean_entropy > 0 and not pd.isna(pert_entropy):
                    d_ent_raw = 1.0 - (pert_entropy / clean_entropy)
                else:
                    d_ent_raw = 0.0
                d_ent = clean_positive(d_ent_raw)

                # D_cal = ECE_pert - ECE_clean; GPT only
                if not pd.isna(clean_ece) and not pd.isna(pert_ece):
                    d_cal_raw = pert_ece - clean_ece
                    d_cal = clean_positive(d_cal_raw)
                    cal_available = True
                else:
                    d_cal = 0.0
                    cal_available = False

                d_fail = get_failure_severity(fail_df, model, pert)

                rci = (
                    LAMBDA_ACC * d_acc
                    + LAMBDA_CAL * d_cal
                    + LAMBDA_ENT * d_ent
                    + LAMBDA_FAIL * d_fail
                )

                rows.append({
                    "dataset": dataset_name,
                    "model": model,
                    "perturbation": pert,
                    "clean_accuracy_percent": clean_acc,
                    "perturbed_accuracy_percent": pert_acc,
                    "clean_entropy": clean_entropy,
                    "perturbed_entropy": pert_entropy,
                    "clean_ece": clean_ece,
                    "perturbed_ece": pert_ece,
                    "calibration_available": cal_available,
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

    model_summary = (
        out_df.groupby(["dataset", "model"])
        .agg(
            mean_RCI=("RCI", "mean"),
            max_RCI=("RCI", "max"),
            mean_D_acc=("D_acc", "mean"),
            mean_D_cal=("D_cal", "mean"),
            mean_D_ent=("D_ent", "mean"),
            mean_D_fail=("D_fail", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "mean_RCI"], ascending=[True, False])
    )

    model_out = BASE / "full_rci_model_dataset_summary.csv"
    model_summary.to_csv(model_out, index=False)

    perturb_summary = (
        out_df.groupby(["dataset", "perturbation"])
        .agg(
            mean_RCI=("RCI", "mean"),
            mean_D_acc=("D_acc", "mean"),
            mean_D_cal=("D_cal", "mean"),
            mean_D_ent=("D_ent", "mean"),
            mean_D_fail=("D_fail", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "mean_RCI"], ascending=[True, False])
    )

    pert_out = BASE / "full_rci_perturbation_summary.csv"
    perturb_summary.to_csv(pert_out, index=False)

    print("=" * 80)
    print(f"Saved full RCI: {OUT}")
    print(f"Saved model summary: {model_out}")
    print(f"Saved perturbation summary: {pert_out}")
    print("=" * 80)

    print("\nModel-dataset summary:")
    print(model_summary)

    print("\nTop fragile conditions:")
    print(out_df.sort_values("RCI", ascending=False).head(20))


if __name__ == "__main__":
    main()