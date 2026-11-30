import argparse
import pandas as pd
from pathlib import Path


DOMAINS = [
    "stereochemistry",
    "phase_diagrams",
    "molecular_geometry",
    "titration_curves",
    "symbolic_reasoning",
    "graph_interpretation",
    "coulombic_reasoning",
    "dipole_moments",
    "reaction_mechanisms",
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--predictions", required=True)
    parser.add_argument("--tags", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)

    args = parser.parse_args()

    preds = pd.read_csv(args.predictions)
    tags = pd.read_csv(args.tags)

    preds["correct"] = (
        preds["correct"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )

    merged = preds.merge(
        tags,
        on="question_id",
        how="inner",
    )

    rows = []

    for domain in DOMAINS:

        mask = merged["tags"].fillna("").str.contains(domain)

        sub = merged[mask]

        if len(sub) == 0:
            continue

        rows.append({
            "model": args.model,
            "domain": domain,
            "num_questions": len(sub),
            "correct": int(sub["correct"].sum()),
            "accuracy": float(sub["correct"].mean()),
            "accuracy_percent": float(
                sub["correct"].mean() * 100
            ),
        })

    result = pd.DataFrame(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(out, index=False)

    print("=" * 80)
    print(f"Saved: {out}")
    print(result.sort_values(
        "accuracy_percent",
        ascending=False,
    ))
    print("=" * 80)


if __name__ == "__main__":
    main()