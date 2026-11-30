import argparse
import math
import pandas as pd
from pathlib import Path
from collections import Counter


def entropy(values):
    counts = Counter(values)
    total = sum(counts.values())

    h = 0.0
    for c in counts.values():
        p = c / total
        h -= p * math.log2(p)

    max_h = math.log2(len(counts)) if len(counts) > 1 else 1.0
    return h, h / max_h if max_h > 0 else 0.0, len(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = []

    for csv_path, model in zip(args.inputs, args.models):
        df = pd.read_csv(csv_path)

        df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1"])

        preds = df["prediction"].astype(str).str.upper().str.strip().tolist()
        h, norm_h, unique_preds = entropy(preds)

        rows.append({
            "dataset": args.dataset,
            "model": model,
            "num_questions": len(df),
            "correct": int(df["correct"].sum()),
            "accuracy": float(df["correct"].mean()),
            "accuracy_percent": float(df["correct"].mean() * 100),
            "unique_predictions": unique_preds,
            "entropy": h,
            "normalized_entropy": norm_h,
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)

    print("=" * 80)
    print(f"Saved: {out}")
    print(result)
    print("=" * 80)


if __name__ == "__main__":
    main()