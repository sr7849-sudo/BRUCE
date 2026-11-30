import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    models = sorted(set(df["model_1"]).union(set(df["model_2"])))

    matrix = pd.DataFrame(1.0, index=models, columns=models)

    for _, row in df.iterrows():
        m1 = row["model_1"]
        m2 = row["model_2"]
        val = row["agreement_rate"]
        matrix.loc[m1, m2] = val
        matrix.loc[m2, m1] = val

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(matrix.values, vmin=0, vmax=1)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=30, ha="right")

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)

    for i in range(len(models)):
        for j in range(len(models)):
            ax.text(
                j,
                i,
                f"{matrix.values[i, j]:.2f}",
                ha="center",
                va="center",
            )

    ax.set_title("ScienceQA Model Agreement Matrix")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Agreement Rate")

    plt.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()