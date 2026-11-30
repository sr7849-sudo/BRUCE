from pathlib import Path
import math
import re
import pandas as pd

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"
ROBUST_DIR = BASE / "outputs" / "perturb_scaling"
OUT = BASE / "outputs" / "advanced_metrics" / "robustness_entropy_summary.csv"

MODEL_MAP = {
    "gpt41": "GPT-4.1",
    "internvl": "InternVL2.5-8B",
    "llava": "LLaVA-NeXT-Mistral-7B",
    "qwen25vl72b": "Qwen2.5-VL-72B-Instruct",
    "claude_opus47": "Claude Opus 4.7",
    "gemini35flash": "Gemini 3.5 Flash",
    "chemvlm8b": "ChemVLM-8B",
}

DATASET_MAP = {
    "mathvista": "MathVista-MCQ",
    "scienceqa": "ScienceQA-Chemistry",
    "mmjee": "MMJEE-Chemistry-MCQ",
}

EXCLUDE_MODEL_KEYS = {"qwen3p7max"}

MODEL_KEYS = sorted(MODEL_MAP.keys(), key=len, reverse=True)
DATASET_KEYS = sorted(DATASET_MAP.keys(), key=len, reverse=True)


def entropy(vals):
    vals = [str(v) for v in vals if str(v).strip() not in ["", "nan", "ERROR"]]
    if not vals:
        return 0.0, 0

    counts = pd.Series(vals).value_counts()
    probs = counts / counts.sum()
    h = -sum(p * math.log2(p) for p in probs if p > 0)
    return h, len(counts)


def parse_name(path):
    name = path.stem

    if name.endswith("_summary"):
        return None

    # Remove optional suffix.
    name = name.replace("_reasoning_diagnostic", "")

    model_key = None
    for mk in MODEL_KEYS:
        if name.startswith(mk + "_"):
            model_key = mk
            rest = name[len(mk) + 1:]
            break

    if model_key is None or model_key in EXCLUDE_MODEL_KEYS:
        return None

    dataset_key = None
    for dk in DATASET_KEYS:
        if rest.startswith(dk + "_"):
            dataset_key = dk
            perturb = rest[len(dk) + 1:]
            break

    if dataset_key is None:
        return None

    return model_key, dataset_key, perturb


rows = []

for f in sorted(ROBUST_DIR.glob("*.csv")):
    parsed = parse_name(f)

    if parsed is None:
        continue

    df = pd.read_csv(f)

    if "prediction" not in df.columns:
        continue

    model_key, dataset_key, perturb = parsed

    preds = df["prediction"].astype(str).tolist()
    h, unique = entropy(preds)
    norm_h = h / math.log2(unique) if unique > 1 else 0.0

    rows.append({
        "dataset": DATASET_MAP[dataset_key],
        "dataset_key": dataset_key,
        "model": MODEL_MAP[model_key],
        "model_key": model_key,
        "perturbation": perturb,
        "num_samples": len(df),
        "unique_predictions": unique,
        "entropy": h,
        "normalized_entropy": norm_h,
    })

out = pd.DataFrame(rows)

out = out.sort_values(["dataset", "model", "perturbation"])
out.to_csv(OUT, index=False)

print("Saved:", OUT)
print("Rows:", len(out))
print(out.groupby(["model", "dataset"]).size())