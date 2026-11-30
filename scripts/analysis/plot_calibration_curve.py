import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bins", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    bins = pd.read_csv(args.bins)
    summary = pd.read_csv(args.summary).iloc[0]

    nonempty = bins[bins["count"] > 0].copy()

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="Perfect calibration",
    )

    ax.plot(
        nonempty["avg_confidence"],
        nonempty["accuracy"],
        marker="o",
        linewidth=2,
        label="GPT-4.1",
    )

    for _, row in nonempty.iterrows():
        ax.text(
            row["avg_confidence"],
            row["accuracy"],
            str(int(row["count"])),
            fontsize=8,
            ha="center",
            va="bottom",
        )

    ax.set_xlabel("Average Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(
        f"ScienceQA Calibration Curve\n"
        f"ECE={summary['ece']:.3f}, "
        f"Acc={summary['overall_accuracy']:.3f}, "
        f"Conf={summary['average_confidence']:.3f}"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()

    plt.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)

    print(f"Saved: {out}")


if __name__ == "__main__":
    main()