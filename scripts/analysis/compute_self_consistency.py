import argparse
from pathlib import Path
from collections import Counter

import pandas as pd


def majority_vote(preds):
    preds = [str(x).strip().upper() for x in preds]
    return Counter(preds).most_common(1)[0][0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if "question_id" in df.columns:
        group_key = "question_id"
    elif "idx" in df.columns:
        group_key = "idx"
    else:
        df["row_id"] = df.index // df["run_id"].nunique()
        group_key = "row_id"

    rows = []

    for qid, sub in df.groupby(group_key):
        gt = str(sub["ground_truth"].iloc[0]).strip().upper()
        qtype = sub["question_type"].iloc[0] if "question_type" in sub.columns else "MCQ"

        maj = majority_vote(sub["prediction"])
        consistency = sub["prediction"].astype(str).str.upper().str.strip().value_counts().max() / len(sub)

        rows.append({
            group_key: qid,
            "question_type": qtype,
            "ground_truth": gt,
            "majority_prediction": maj,
            "correct": maj == gt,
            "consistency_rate": consistency,
            "num_runs": len(sub),
        })

    result = pd.DataFrame(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)

    print("=" * 80)
    print(f"Saved: {out}")
    print("Correct:", result["correct"].sum(), "/", len(result))
    print("Accuracy:", result["correct"].mean() * 100)
    print("Avg consistency:", result["consistency_rate"].mean() * 100)
    print(result.groupby("question_type")["correct"].agg(["count", "sum", "mean"]))
    print("=" * 80)


if __name__ == "__main__":
    main()
