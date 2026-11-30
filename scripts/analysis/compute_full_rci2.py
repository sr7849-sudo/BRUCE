from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval" / "outputs" / "advanced_metrics"
COMPACT = BASE / "perturb_scaling_compact.csv"

OUT_FULL = BASE / "full_rci_summary.csv"
OUT_MODEL = BASE / "full_rci_model_dataset_summary.csv"
OUT_PERT = BASE / "full_rci_perturbation_summary.csv"

LAMBDA_ACC = 0.70
LAMBDA_FAIL = 0.30

EXCLUDE_MODELS = {"Qwen3.7-Max"}

PERTURBS = ["blur", "rotate", "contrast", "crop"]


def main():
    df = pd.read_csv(COMPACT)

    df = df[~df["model"].isin(EXCLUDE_MODELS)].copy()

    # Normalize names
    df["perturb_type"] = df["perturb_type"].replace({
        "low_contrast": "contrast",
    })

    rows = []

    for (model, dataset), g in df.groupby(["model", "dataset"]):
        clean = g[g["perturb_type"] == "clean"]

        if clean.empty:
            print(f"[SKIP] no clean baseline: {model} / {dataset}")
            continue

        clean_acc = float(clean["accuracy_percent"].iloc[0])

        for perturb in PERTURBS:
            gp = g[g["perturb_type"] == perturb].copy()

            if gp.empty:
                continue

            for _, r in gp.iterrows():
                pert_acc = float(r["accuracy_percent"])
                severity = float(r["severity_num"])

                if clean_acc > 0:
                    d_acc = max(0.0, 1.0 - pert_acc / clean_acc)
                else:
                    d_acc = 0.0

                d_fail = max(0.0, 1.0 - pert_acc / 100.0)

                rci = LAMBDA_ACC * d_acc + LAMBDA_FAIL * d_fail

                rows.append({
                    "dataset": dataset,
                    "model": model,
                    "perturbation": perturb,
                    "severity": severity,
                    "clean_accuracy_percent": clean_acc,
                    "perturbed_accuracy_percent": pert_acc,
                    "D_acc": d_acc,
                    "D_cal": np.nan,
                    "D_ent": np.nan,
                    "D_fail": d_fail,
                    "RCI": rci,
                    "lambda_acc": LAMBDA_ACC,
                    "lambda_cal": 0.0,
                    "lambda_ent": 0.0,
                    "lambda_fail": LAMBDA_FAIL,
                })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_FULL, index=False)

    model_summary = (
        out.groupby(["dataset", "model"])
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

    model_summary.to_csv(OUT_MODEL, index=False)

    perturb_summary = (
        out.groupby(["dataset", "perturbation"])
        .agg(
            mean_RCI=("RCI", "mean"),
            mean_D_acc=("D_acc", "mean"),
            mean_D_fail=("D_fail", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "mean_RCI"], ascending=[True, False])
    )

    perturb_summary.to_csv(OUT_PERT, index=False)

    print("Saved:", OUT_FULL)
    print("Saved:", OUT_MODEL)
    print("Saved:", OUT_PERT)
    print(model_summary.to_string(index=False))


if __name__ == "__main__":
    main()