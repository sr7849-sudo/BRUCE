from pathlib import Path
import csv
import itertools

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"
OUT_DIR = BASE / "outputs/spatial_reasoning_diagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

datasets = ["scienceqa", "mmjee"]
models = ["gpt41", "internvl"]
directions = ["topdown", "bottomup", "lefttoright", "righttoleft"]
steps = [0, 1, 2, 3, 4]
num_parts = 5

rows = []
for dataset, model, direction, step in itertools.product(datasets, models, directions, steps):
    rows.append({
        "dataset": dataset,
        "model": model,
        "direction": direction,
        "step": step,
        "severity": step / num_parts,
        "num_parts": num_parts,
    })

out = OUT_DIR / "spatial_reasoning_tasks_scienceqa_mmjee.csv"

with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Saved:", out)
print("Tasks:", len(rows))