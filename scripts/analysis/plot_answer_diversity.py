import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="Answer Diversity")
    args = parser.parse_args()

    rows = []

    for path in args.inputs:
        df = pd.read_csv(path)
        rows.append(df.iloc[0])

    df = pd.DataFrame(rows)

    models = df["model"].tolist()
    values = df["normalized_entropy"].tolist()

    fig, ax = plt.subplots(figsize=(7, 4))

    bars = ax.bar(models, values)

    ax.set_ylabel("Normalized Entropy")
    ax.set_title(args.title)
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=20)

    # value labels
    for i, v in enumerate(values):
        ax.text(
            i,
            v + 0.02,
            f"{v:.2f}",
            ha="center",
            fontsize=11,
            color="black",
        )

    plt.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out, dpi=300)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()