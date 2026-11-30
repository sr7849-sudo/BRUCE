import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PERTURB_ORDER = ["clean", "blur", "low_contrast", "crop", "rotate"]
PERTURB_LABELS = ["Clean", "Blur", "Low Contrast", "Crop", "Rotate"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/mathvista_robustness_accuracy_pivot.csv",
    )
    parser.add_argument(
        "--out",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/figures/mathvista_robustness_bar.png",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    model_col = "model"
    models = df[model_col].tolist()

    x = range(len(PERTURB_ORDER))
    width = 0.22

    fig, ax = plt.subplots(figsize=(8.5, 4.5))

    for i, model in enumerate(models):
        values = [
            float(df.loc[df[model_col] == model, p].iloc[0])
            for p in PERTURB_ORDER
        ]

        offsets = [j + (i - 1) * width for j in x]

        colors = ['#800020', '#CA0123', '#FFC0CB']

        bars = ax.bar(
            offsets,
            values,
            width,
            label=model,
            color=colors[i],
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="black",
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(PERTURB_LABELS)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MathVista Robustness Under Visual Perturbations")
    ax.set_ylim(20, 85)
    ax.legend(frameon=False, ncol=1)

    plt.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)

    print(f"Saved: {out}")


if __name__ == "__main__":
    main()