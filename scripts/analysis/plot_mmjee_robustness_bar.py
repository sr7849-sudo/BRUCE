import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PERTURB_ORDER = ["clean", "blur", "low_contrast", "crop", "rotate"]
PERTURB_LABELS = ["Clean", "Blur", "Low Contrast", "Crop", "Rotate"]

COLORS = ["#800020", "#CA0123", "#FFC0CB"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/mmjee_robustness_accuracy_pivot.csv",
    )
    parser.add_argument(
        "--out",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/figures/mmjee_robustness_bar.png",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    models = df["model"].tolist()

    x = range(len(PERTURB_ORDER))
    width = 0.22

    fig, ax = plt.subplots(figsize=(8.5, 4.5))

    for i, model in enumerate(models):
        values = [
            float(df.loc[df["model"] == model, p].iloc[0])
            for p in PERTURB_ORDER
        ]

        offsets = [j + (i - 1) * width for j in x]

        bars = ax.bar(
            offsets,
            values,
            width,
            label=model,
            color=COLORS[i],
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="black",
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(PERTURB_LABELS)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MMJEE Robustness Under Visual Perturbations")

    # MMJEE accuracies are low, so start from 0
    ax.set_ylim(0, 40)

    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
    )

    ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)

    print(f"Saved: {out}")


if __name__ == "__main__":
    main()