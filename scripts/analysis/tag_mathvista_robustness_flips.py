import argparse
import base64
import csv
import json
import re
import tempfile
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"
client = OpenAI()

PERTURBATIONS = ["blur", "low_contrast", "crop", "rotate"]

FAILURE_TYPES = [
    "geometric_reasoning_failure",
    "algebraic_reasoning_failure",
    "arithmetic_computation_error",
    "statistical_reasoning_failure",
    "logical_reasoning_failure",
    "visual_grounding_failure",
]


MODEL_FILES = {
    "GPT-4.1": {
        "prefix": "gpt41_mathvista",
    },
    "InternVL2.5-8B": {
        "prefix": "internvl_mathvista",
    },
    "LLaVA-NeXT-Mistral-7B": {
        "prefix": "llava_mathvista",
    },
}


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def parse_json(raw):
    try:
        return json.loads(raw)
    except Exception:
        pass

    m = re.search(r"\{.*\}", str(raw), re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    return {
        "failure_type": "visual_grounding_failure",
        "confidence": 0.5,
        "brief_reason": "parse_failed",
    }


def safe_bool(x):
    return str(x).strip().lower() in ["true", "1", "yes"]


def make_prompt(question, choices, gt, clean_pred, pert_pred, perturbation):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

    types = "\n".join([f"- {x}" for x in FAILURE_TYPES])

    return f"""You are analyzing a MathVista robustness failure.

The model answered correctly on the clean image but incorrectly after a visual perturbation.

Perturbation: {perturbation}

Question:
{question}

Options:
{opts}

Ground truth: {gt}
Clean prediction: {clean_pred}
Perturbed prediction: {pert_pred}

Classify the dominant induced reasoning failure using exactly one label from:
{types}

Definitions:
- geometric_reasoning_failure: failed spatial, geometric, coordinate, angle, or shape reasoning.
- algebraic_reasoning_failure: failed symbolic/algebraic manipulation.
- arithmetic_computation_error: failed numerical calculation or arithmetic.
- statistical_reasoning_failure: failed chart, graph, probability, trend, or statistical interpretation.
- logical_reasoning_failure: failed multi-step logical deduction or reasoning chain.
- visual_grounding_failure: failed to correctly associate image evidence with the reasoning process.

Return ONLY valid JSON:
{{
  "failure_type": "label",
  "confidence": 0.0,
  "brief_reason": "short reason"
}}
"""


def load_mathvista_samples():
    ds = load_dataset("AI4Math/MathVista", split="testmini")

    return [
        x for x in ds
        if x["question_type"] == "multi_choice"
        and x.get("decoded_image", None) is not None
        and x.get("choices", None) is not None
    ]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--robustness_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/robustness",
    )

    parser.add_argument(
        "--out_csv",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/mathvista_robustness_flip_taxonomy.csv",
    )

    parser.add_argument(
        "--max_flips_per_model_pert",
        type=int,
        default=-1,
    )

    args = parser.parse_args()

    robustness_dir = Path(args.robustness_dir)
    out_csv = Path(args.out_csv)

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print("Loading MathVista...")
    samples = load_mathvista_samples()
    print(f"MathVista MCQ samples: {len(samples)}")

    fieldnames = [
        "dataset",
        "model",
        "perturbation",
        "idx",
        "ground_truth",
        "clean_prediction",
        "perturbed_prediction",
        "failure_type",
        "confidence",
        "brief_reason",
        "raw_output",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for model_name, cfg in MODEL_FILES.items():

            prefix = cfg["prefix"]

            clean_path = robustness_dir / f"{prefix}_clean.csv"

            if not clean_path.exists():
                print(f"Missing clean file: {clean_path}")
                continue

            clean_df = pd.read_csv(clean_path)
            clean_df["correct_bool"] = clean_df["correct"].apply(safe_bool)

            for perturbation in PERTURBATIONS:

                pert_path = robustness_dir / f"{prefix}_{perturbation}.csv"

                if not pert_path.exists():
                    print(f"Missing perturbation file: {pert_path}")
                    continue

                pert_df = pd.read_csv(pert_path)
                pert_df["correct_bool"] = pert_df["correct"].apply(safe_bool)

                merged = clean_df.merge(
                    pert_df,
                    on="idx",
                    suffixes=("_clean", "_pert"),
                )

                flips = merged[
                    (merged["correct_bool_clean"] == True)
                    & (merged["correct_bool_pert"] == False)
                ].copy()

                if args.max_flips_per_model_pert > 0:
                    flips = flips.head(args.max_flips_per_model_pert)

                print(
                    f"{model_name} | {perturbation}: "
                    f"{len(flips)} flips"
                )

                for _, row in flips.iterrows():

                    idx = int(row["idx"])

                    if idx >= len(samples):
                        continue

                    sample = samples[idx]

                    gt = row.get("ground_truth_clean", "")
                    clean_pred = row.get("prediction_clean", "")
                    pert_pred = row.get("prediction_pert", "")

                    question = sample.get("query", "")
                    choices = sample.get("choices", [])

                    prompt = make_prompt(
                        question,
                        choices,
                        gt,
                        clean_pred,
                        pert_pred,
                        perturbation,
                    )

                    image_url = pil_to_data_url(sample["decoded_image"])

                    print(
                        f"Tagging {model_name} "
                        f"{perturbation} idx={idx}"
                    )

                    try:
                        response = client.responses.create(
                            model=MODEL_NAME,
                            input=[
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "input_text",
                                            "text": prompt,
                                        },
                                        {
                                            "type": "input_image",
                                            "image_url": image_url,
                                        },
                                    ],
                                }
                            ],
                            temperature=0,
                            max_output_tokens=160,
                        )

                        raw = response.output_text.strip()
                        parsed = parse_json(raw)

                    except Exception as e:
                        raw = f"ERROR: {e}"

                        parsed = {
                            "failure_type": "visual_grounding_failure",
                            "confidence": 0.0,
                            "brief_reason": raw,
                        }

                    ft = parsed.get(
                        "failure_type",
                        "visual_grounding_failure",
                    )

                    if ft not in FAILURE_TYPES:
                        ft = "visual_grounding_failure"

                    writer.writerow({
                        "dataset": "MathVista",
                        "model": model_name,
                        "perturbation": perturbation,
                        "idx": idx,
                        "ground_truth": gt,
                        "clean_prediction": clean_pred,
                        "perturbed_prediction": pert_pred,
                        "failure_type": ft,
                        "confidence": parsed.get("confidence", ""),
                        "brief_reason": parsed.get("brief_reason", ""),
                        "raw_output": raw,
                    })

                    f.flush()

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()