import argparse
from pathlib import Path

import pandas as pd


PERTURB_ORDER = ["clean", "blur", "low_contrast", "crop", "rotate"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robustness_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/robustness",
    )
    parser.add_argument(
        "--out_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics",
    )
    args = parser.parse_args()

    robustness_dir = Path(args.robustness_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(robustness_dir.glob("*_mathvista_*_summary.csv"))

    if not files:
        raise FileNotFoundError(f"No summary files found in {robustness_dir}")

    dfs = []

    for f in files:
        df = pd.read_csv(f)

        # Standardize possible older summary files
        if "accuracy_percent" not in df.columns:
            df["accuracy_percent"] = df["accuracy"] * 100

        if "perturbation" not in df.columns:
            name = f.stem
            for p in PERTURB_ORDER:
                if p in name:
                    df["perturbation"] = p
                    break

        if "dataset" not in df.columns:
            df["dataset"] = "MathVista-MCQ"

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)

    keep_cols = [
        "model",
        "dataset",
        "perturbation",
        "num_questions",
        "correct",
        "accuracy",
        "accuracy_percent",
        "avg_latency_sec",
        "benchmark_time_sec",
        "peak_vram_allocated_gb",
        "peak_vram_reserved_gb",
    ]

    keep_cols = [c for c in keep_cols if c in all_df.columns]
    all_df = all_df[keep_cols]

    all_df["perturbation"] = pd.Categorical(
        all_df["perturbation"],
        categories=PERTURB_ORDER,
        ordered=True,
    )

    all_df = all_df.sort_values(["model", "perturbation"])

    combined_out = out_dir / "mathvista_robustness_summary.csv"
    all_df.to_csv(combined_out, index=False)

    # Pivot accuracy table
    acc_pivot = all_df.pivot_table(
        index="model",
        columns="perturbation",
        values="accuracy_percent",
        aggfunc="first",
    ).reset_index()

    for p in PERTURB_ORDER:
        if p not in acc_pivot.columns:
            acc_pivot[p] = None

    acc_pivot = acc_pivot[["model"] + PERTURB_ORDER]

    # Accuracy drops relative to clean
    drop_df = acc_pivot.copy()

    for p in PERTURB_ORDER:
        if p == "clean":
            continue
        drop_df[f"{p}_drop"] = drop_df["clean"] - drop_df[p]

    drop_cols = ["model", "clean"] + [f"{p}_drop" for p in PERTURB_ORDER if p != "clean"]
    drop_df = drop_df[drop_cols]

    # Worst drop
    drop_only_cols = [c for c in drop_df.columns if c.endswith("_drop")]

    drop_df["worst_drop"] = drop_df[drop_only_cols].max(axis=1)
    drop_df["most_sensitive_perturbation"] = (
        drop_df[drop_only_cols]
        .idxmax(axis=1)
        .str.replace("_drop", "", regex=False)
    )

    acc_out = out_dir / "mathvista_robustness_accuracy_pivot.csv"
    drop_out = out_dir / "mathvista_robustness_drop_summary.csv"

    acc_pivot.to_csv(acc_out, index=False)
    drop_df.to_csv(drop_out, index=False)

    print("=" * 80)
    print(f"Saved combined summary: {combined_out}")
    print(f"Saved accuracy pivot:    {acc_out}")
    print(f"Saved drop summary:      {drop_out}")
    print("=" * 80)
    print("\nAccuracy Pivot:")
    print(acc_pivot)
    print("\nDrop Summary:")
    print(drop_df)
    print("=" * 80)


if __name__ == "__main__":
    main()