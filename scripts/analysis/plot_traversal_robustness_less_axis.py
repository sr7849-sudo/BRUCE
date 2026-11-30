from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"

SUMMARY_CSV = (
    BASE
    / "outputs/advanced_metrics/spatial_traversal/spatial_traversal_summary.csv"
)

FIG_DIR = (
    BASE
    / "outputs/advanced_metrics/spatial_traversal/figures/less-axis"
)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DIRECTIONS = ["topdown", "bottomup", "lefttoright", "righttoleft"]


def plot_traversal_robustness_less_axis(summary: pd.DataFrame):
    # Remove clean / no-crop point
    summary = summary[summary["severity"] > 0.0].copy()

    for (model, dataset), g in summary.groupby(["model", "dataset"]):
        plt.figure(figsize=(6.5, 3.8))

        for direction in DIRECTIONS:
            gd = g[g["direction"] == direction].sort_values("severity")

            if gd.empty:
                continue

            plt.plot(
                gd["severity"],
                gd["accuracy_percent"],
                marker="o",
                linewidth=1.8,
                label=direction,
            )

        plt.xlabel("Cumulative crop fraction")
        plt.ylabel("Accuracy (%)")
        plt.title(f"Spatial traversal robustness: {model} on {dataset}")

        # Start x-axis after clean condition
        plt.xlim(0.15, 0.85)
        plt.xticks([0.2, 0.4, 0.6, 0.8])

        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()

        out = FIG_DIR / f"traversal_robustness_less_axis_{model}_{dataset}.png"
        plt.savefig(out, dpi=300)
        plt.close()

        print("[Saved]", out)


def main():
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(
            f"Missing summary file: {SUMMARY_CSV}\n"
            "Run the original spatial traversal analysis script first."
        )

    summary = pd.read_csv(SUMMARY_CSV)

    required_cols = {
        "model",
        "dataset",
        "direction",
        "severity",
        "accuracy_percent",
    }

    missing = required_cols - set(summary.columns)
    if missing:
        raise ValueError(f"Missing required columns in summary CSV: {missing}")

    plot_traversal_robustness_less_axis(summary)

    print("=" * 80)
    print("Saved less-axis traversal figures to:", FIG_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()