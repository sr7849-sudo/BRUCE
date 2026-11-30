import argparse
import math
import pandas as pd
from collections import Counter
from pathlib import Path


def entropy(counts):
    total = sum(counts)
    if total == 0:
        return 0.0

    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    preds = df["prediction"].astype(str).str.upper().str.strip()
    counts = Counter(preds)

    h = entropy(counts.values())
    max_h = math.log2(len(counts)) if len(counts) > 1 else 1.0
    norm_h = h / max_h if max_h > 0 else 0.0

    rows = []
    for pred, count in sorted(counts.items()):
        rows.append({
            "model": args.model,
            "prediction": pred,
            "count": count,
            "percentage": count / len(preds),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    dist_path = out.with_name(out.stem + "_distribution.csv")
    pd.DataFrame(rows).to_csv(dist_path, index=False)

    summary = pd.DataFrame([{
        "model": args.model,
        "num_samples": len(preds),
        "unique_predictions": len(counts),
        "entropy": h,
        "normalized_entropy": norm_h,
    }])

    summary.to_csv(out, index=False)

    print("=" * 80)
    print(f"Saved summary: {out}")
    print(f"Saved distribution: {dist_path}")
    print(summary)
    print("=" * 80)


if __name__ == "__main__":
    main()