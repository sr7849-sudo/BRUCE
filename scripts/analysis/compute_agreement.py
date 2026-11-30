import argparse
import pandas as pd
from pathlib import Path
from itertools import combinations


def get_key(df):
    if "question_id" in df.columns:
        return "question_id"

    if "idx" in df.columns:
        return "idx"

    df = df.copy()
    df["row_id"] = range(len(df))
    return "row_id", df


def normalize_pred(s):
    return s.astype(str).str.upper().str.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    assert len(args.inputs) == len(args.models), "inputs and models must match"

    merged = None
    merge_key = None

    for csv_path, model_name in zip(args.inputs, args.models):
        df = pd.read_csv(csv_path)

        if "question_id" in df.columns:
            key = "question_id"
        elif "idx" in df.columns:
            key = "idx"
        else:
            key = "row_id"
            df["row_id"] = range(len(df))

        if "prediction" not in df.columns:
            raise ValueError(f"{csv_path} has no prediction column")

        if "correct" not in df.columns:
            raise ValueError(f"{csv_path} has no correct column")

        small = df[[key, "prediction", "correct"]].copy()
        small = small.rename(columns={
            "prediction": f"{model_name}_prediction",
            "correct": f"{model_name}_correct",
        })

        if merged is None:
            merged = small
            merge_key = key
        else:
            if merge_key != key:
                # fallback to row_id if keys are inconsistent
                merged = merged.reset_index(drop=True)
                small = small.reset_index(drop=True)

                merged["row_id"] = range(len(merged))
                small["row_id"] = range(len(small))

                merge_key = "row_id"

            merged = merged.merge(small, on=merge_key, how="inner")

    rows = []

    for m1, m2 in combinations(args.models, 2):
        p1 = f"{m1}_prediction"
        p2 = f"{m2}_prediction"

        agreement = normalize_pred(merged[p1]) == normalize_pred(merged[p2])

        rows.append({
            "model_1": m1,
            "model_2": m2,
            "shared_questions": len(merged),
            "agreement_count": int(agreement.sum()),
            "agreement_rate": float(agreement.mean()),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)

    merged_out = out.with_name(out.stem + "_merged_predictions.csv")
    merged.to_csv(merged_out, index=False)

    print("=" * 80)
    print(f"Saved agreement: {out}")
    print(f"Saved merged predictions: {merged_out}")
    print(result)
    print("=" * 80)


if __name__ == "__main__":
    main()