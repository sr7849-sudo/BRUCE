import argparse
import pandas as pd
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

df = pd.read_csv(args.csv)

summary = (
    df.groupby("failure_type")
    .size()
    .reset_index(name="count")
)

summary["model"] = args.model
summary["percentage"] = summary["count"] / summary["count"].sum() * 100
summary = summary[["model", "failure_type", "count", "percentage"]]

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(args.out, index=False)

print(summary)