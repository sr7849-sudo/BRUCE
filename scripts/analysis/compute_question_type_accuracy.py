import argparse
import pandas as pd
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if "question_type" not in df.columns:
        raise ValueError("CSV does not contain question_type column.")

    df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1"])

    result = (
        df.groupby("question_type")["correct"]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(columns={
            "count": "num_questions",
            "sum": "correct",
            "mean": "accuracy",
        })
    )

    result.insert(0, "model", args.model)
    result["accuracy_percent"] = result["accuracy"] * 100

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)

    print("=" * 80)
    print(f"Saved: {out}")
    print(result)
    print("=" * 80)


if __name__ == "__main__":
    main()