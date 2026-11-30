import ast
import argparse
import pandas as pd

parser = argparse.ArgumentParser()

parser.add_argument("--csv", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--out", required=True)

args = parser.parse_args()

df = pd.read_csv(args.csv)

rows = []

for _, row in df.iterrows():

    meta = row["metadata"]

    try:
        meta = ast.literal_eval(meta)
    except:
        continue

    skills = meta.get("skills", [])

    if not isinstance(skills, list):
        continue

    for s in skills:
        rows.append({
            "skill": s,
            "correct": bool(row["correct"])
        })

skill_df = pd.DataFrame(rows)

out_rows = []

for skill, sub in skill_df.groupby("skill"):

    n = len(sub)
    c = sub["correct"].sum()
    acc = c / n if n else 0

    out_rows.append({
        "model": args.model,
        "skill": skill,
        "num_questions": n,
        "correct": int(c),
        "accuracy": acc,
        "accuracy_percent": acc * 100,
    })

pd.DataFrame(out_rows).sort_values(
    "accuracy_percent",
    ascending=False
).to_csv(args.out, index=False)

print("Saved:", args.out)