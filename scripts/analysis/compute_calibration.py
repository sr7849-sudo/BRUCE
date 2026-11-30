import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out_bins", required=True)
    parser.add_argument("--out_summary", required=True)
    parser.add_argument("--num_bins", type=int, default=10)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    df = df.dropna(subset=["confidence"])
    df["confidence"] = df["confidence"].astype(float)
    df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1"])

    bins = np.linspace(0.0, 1.0, args.num_bins + 1)

    rows = []
    ece = 0.0
    n = len(df)

    for i in range(args.num_bins):
        lo = bins[i]
        hi = bins[i + 1]

        if i == args.num_bins - 1:
            sub = df[(df["confidence"] >= lo) & (df["confidence"] <= hi)]
        else:
            sub = df[(df["confidence"] >= lo) & (df["confidence"] < hi)]

        count = len(sub)

        if count == 0:
            acc = 0.0
            avg_conf = 0.0
            gap = 0.0
        else:
            acc = sub["correct"].mean()
            avg_conf = sub["confidence"].mean()
            gap = abs(acc - avg_conf)
            ece += (count / n) * gap

        rows.append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "bin_lower": lo,
            "bin_upper": hi,
            "count": count,
            "accuracy": acc,
            "avg_confidence": avg_conf,
            "gap": gap,
        })

    bins_df = pd.DataFrame(rows)

    summary = pd.DataFrame([{
        "num_samples": n,
        "num_bins": args.num_bins,
        "overall_accuracy": df["correct"].mean() if n else 0.0,
        "average_confidence": df["confidence"].mean() if n else 0.0,
        "ece": ece,
    }])

    out_bins = Path(args.out_bins)
    out_summary = Path(args.out_summary)

    out_bins.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)

    bins_df.to_csv(out_bins, index=False)
    summary.to_csv(out_summary, index=False)

    print("=" * 80)
    print(f"Saved bins: {out_bins}")
    print(f"Saved summary: {out_summary}")
    print(summary)
    print("=" * 80)


if __name__ == "__main__":
    main()