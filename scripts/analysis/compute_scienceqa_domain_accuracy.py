import argparse
from pathlib import Path

import pandas as pd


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

    preds = preds.copy()
    tags = tags.copy()

    if "idx" not in preds.columns:
        preds["idx"] = range(len(preds))

    preds["correct"] = (
        preds["correct"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )

    merged = preds.merge(tags, on="idx", how="inner")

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
            "accuracy_percent": float(sub["correct"].mean() * 100),
        })

    result = pd.DataFrame(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)

    print(result)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()