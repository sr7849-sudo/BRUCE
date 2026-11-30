import argparse, glob, os
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    files = glob.glob(str(Path(args.in_dir) / "tinychemvl_*_summary.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    out_rows = []

    for dataset in sorted(df["dataset"].unique()):
        d = df[df["dataset"] == dataset]
        clean = d[d["perturb_type"] == "clean"]

        if clean.empty:
            print(f"Missing clean row for {dataset}")
            continue

        clean_acc = float(clean.iloc[0]["accuracy"])

        for _, r in d.iterrows():
            acc = float(r["accuracy"])
            if r["perturb_type"] == "clean":
                rci = 0.0
                retention = 1.0
            else:
                retention = acc / clean_acc if clean_acc > 0 else 0.0
                rci = (clean_acc - acc) / clean_acc if clean_acc > 0 else 0.0

            out_rows.append({
                "model": r["model"],
                "dataset": dataset,
                "perturb_type": r["perturb_type"],
                "severity": r["severity"],
                "perturbation": r["perturbation"],
                "clean_accuracy": clean_acc,
                "perturbed_accuracy": acc,
                "accuracy_drop": clean_acc - acc,
                "retention_ratio": retention,
                "rci": rci,
                "num_questions": r["num_questions"],
                "num_errors": r["num_errors"],
                "num_unknown": r["num_unknown"],
            })

    out = pd.DataFrame(out_rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Saved RCI: {args.out_csv}")


if __name__ == "__main__":
    main()