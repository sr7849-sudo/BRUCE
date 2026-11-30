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
    "ocr_or_visual_parsing",
    "diagram_graph_interpretation",
    "visual_grounding_failure",
    "chemistry_concept_error",
    "symbolic_reasoning",
    "numerical_reasoning",
    "distractor_confusion",
    "answer_formatting",
    "hallucination",
]


MODEL_FILES = {
    "GPT-4.1": {
        "prefix": "gpt41_scienceqa",
    },
    "InternVL2.5-8B": {
        "prefix": "internvl_scienceqa",
    },
    "LLaVA-NeXT-Mistral-7B": {
        "prefix": "llava_scienceqa",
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
        "failure_type": "diagram_graph_interpretation",
        "confidence": 0.5,
        "brief_reason": "parse_failed",
    }


def safe_bool(x):
    return str(x).strip().lower() in ["true", "1", "yes"]


def make_prompt(question, choices, gt, clean_pred, pert_pred, perturbation):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    types = "\n".join([f"- {x}" for x in FAILURE_TYPES])

    return f"""You are analyzing a ScienceQA Chemistry robustness failure.

The model answered correctly on the clean image, but answered incorrectly after a visual perturbation.

Perturbation: {perturbation}

Question:
{question}

Options:
{opts}

Ground truth: {gt}
Clean prediction: {clean_pred}
Perturbed prediction: {pert_pred}

Classify the main induced failure type caused or revealed by the perturbation using exactly one label from:
{types}

Definitions:
- ocr_or_visual_parsing: failed to read text, labels, symbols, or visual details.
- diagram_graph_interpretation: misunderstood a diagram, graph, chart, table, or visual relation.
- visual_grounding_failure: failed to correctly connect image evidence to the question.
- chemistry_concept_error: misunderstood chemistry concept, process, property, or relation.
- symbolic_reasoning: failed symbolic/logical manipulation of information.
- numerical_reasoning: failed quantity, count, magnitude, or calculation reasoning.
- distractor_confusion: selected a plausible but wrong option despite relevant evidence.
- answer_formatting: correct reasoning but wrong output format/letter.
- hallucination: invented unsupported visual or textual content.

Return ONLY valid JSON:
{{
  "failure_type": "label",
  "confidence": 0.0,
  "brief_reason": "short reason"
}}
"""


def load_scienceqa_samples():
    ds = load_dataset("derek-thomas/ScienceQA", split="test")
    return [
        x for x in ds
        if str(x["topic"]).lower() == "chemistry"
        and x.get("image", None) is not None
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robustness_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/robustness",
    )
    parser.add_argument(
        "--out_csv",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/scienceqa_robustness_flip_taxonomy.csv",
    )
    parser.add_argument("--max_flips_per_model_pert", type=int, default=-1)
    args = parser.parse_args()

    robustness_dir = Path(args.robustness_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print("Loading ScienceQA samples...")
    samples = load_scienceqa_samples()
    print(f"ScienceQA Chemistry image samples: {len(samples)}")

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
                    print(f"Missing perturbed file: {pert_path}")
                    continue

                pert_df = pd.read_csv(pert_path)
                pert_df["correct_bool"] = pert_df["correct"].apply(safe_bool)

                merged = clean_df.merge(
                    pert_df,
                    on="idx",
                    suffixes=("_clean", "_pert"),
                )

                flips = merged[
                    (merged["correct_bool_clean"] == True) &
                    (merged["correct_bool_pert"] == False)
                ].copy()

                if args.max_flips_per_model_pert > 0:
                    flips = flips.head(args.max_flips_per_model_pert)

                print(
                    f"{model_name} | {perturbation}: "
                    f"{len(flips)} clean-correct → perturbed-wrong flips"
                )

                for _, row in flips.iterrows():
                    idx = int(row["idx"])

                    if idx >= len(samples):
                        continue

                    sample = samples[idx]

                    gt = row.get("ground_truth_clean", "")
                    clean_pred = row.get("prediction_clean", "")
                    pert_pred = row.get("prediction_pert", "")

                    prompt = make_prompt(
                        question=sample["question"],
                        choices=sample["choices"],
                        gt=gt,
                        clean_pred=clean_pred,
                        pert_pred=pert_pred,
                        perturbation=perturbation,
                    )

                    image_url = pil_to_data_url(sample["image"])

                    print(
                        f"Tagging {model_name} {perturbation} idx={idx} "
                        f"gt={gt} clean={clean_pred} pert={pert_pred}"
                    )

                    try:
                        response = client.responses.create(
                            model=MODEL_NAME,
                            input=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "input_text", "text": prompt},
                                        {"type": "input_image", "image_url": image_url},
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
                            "failure_type": "diagram_graph_interpretation",
                            "confidence": 0.0,
                            "brief_reason": raw,
                        }

                    ft = parsed.get("failure_type", "diagram_graph_interpretation")
                    if ft not in FAILURE_TYPES:
                        ft = "diagram_graph_interpretation"

                    writer.writerow({
                        "dataset": "ScienceQA-Chemistry",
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