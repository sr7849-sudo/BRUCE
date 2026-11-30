from pathlib import Path
import csv
import itertools

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"
OUT = BASE / "outputs/spatial_crop_traversal"
OUT.mkdir(parents=True, exist_ok=True)

TASK_CSV = OUT / "spatial_crop_tasks.csv"

datasets = ["scienceqa", "mathvista", "mmjee"]

models = [
    "gpt41",
    "internvl",
    "llava",
    "qwen/qwen3.7-max",
    "google/gemini-3.5-flash",
]
directions = ["topdown", "bottomup", "lefttoright", "righttoleft"]

# cumulative crop sequence: clean + 1/5, 2/5, 3/5, 4/5
num_parts = 5
steps = [0, 1, 2, 3, 4]

rows = []
for dataset, model, direction, step in itertools.product(datasets, models, directions, steps):
    rows.append({
        "dataset": dataset,
        "model": model,
        "direction": direction,
        "step": step,
        "num_parts": num_parts,
        "crop_fraction": step / num_parts,
        "is_clean": int(step == 0),
    })

with open(TASK_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {TASK_CSV}")
print(f"Tasks: {len(rows)}")