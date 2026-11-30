import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    dfs = [pd.read_csv(p) for p in args.inputs]
    df = pd.concat(dfs, ignore_index=True)

    pivot = df.pivot_table(
        index="domain",
        columns="model",
        values="accuracy_percent",
        aggfunc="mean",
    )

    pivot = pivot.sort_index()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(
    pivot.values,
    aspect="auto",
    cmap="YlOrRd",
    )

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")

    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if pd.notna(val):

                ax.text(
                    j,
                    i,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=11,
                    fontweight="bold",
                )

    ax.set_title("ScienceQA Chemistry MCQ Domain Accuracy")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Accuracy (%)")

    plt.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()