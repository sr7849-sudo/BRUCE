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

FAILURE_TYPES = [
    "visual_grounding_failure",
    "geometric_reasoning_failure",
    "algebraic_reasoning_failure",
    "arithmetic_computation_error",
    "statistical_reasoning_failure",
    "logical_reasoning_failure",
    "multi_step_reasoning_failure",
    "distractor_bias",
    "answer_formatting",
    "hallucination",
]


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

    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    return {
        "failure_type": "multi_step_reasoning_failure",
        "confidence": 0.5,
        "brief_reason": "parse_failed",
    }


def make_prompt(query, choices, gt, pred, metadata):
    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )
    types = "\n".join([f"- {x}" for x in FAILURE_TYPES])

    return f"""You are analyzing a failed MathVista visual reasoning prediction.

Question:
{query}

Options:
{opts}

Ground truth: {gt}
Model prediction: {pred}

Metadata:
{metadata}

Classify the main failure type using exactly one label from:
{types}

Definitions:
- visual_grounding_failure: model misread or failed to use the image/diagram/chart.
- geometric_reasoning_failure: geometry, spatial relation, angles, shapes, or coordinate reasoning error.
- algebraic_reasoning_failure: equation setup, symbolic manipulation, or formula reasoning error.
- arithmetic_computation_error: calculation mistake after mostly correct setup.
- statistical_reasoning_failure: chart, probability, statistics, distribution, or data interpretation error.
- logical_reasoning_failure: invalid logical inference or comparison.
- multi_step_reasoning_failure: failed multi-hop reasoning involving several steps.
- distractor_bias: selected a plausible distractor despite enough information.
- answer_formatting: correct reasoning but wrong output format/letter.
- hallucination: invented unsupported visual/textual information.

Return ONLY valid JSON:
{{
  "failure_type": "label",
  "confidence": 0.0,
  "brief_reason": "short reason"
}}
"""


print("Loading MathVista...")
ds = load_dataset("AI4Math/MathVista", split="testmini")

samples = [
    x for x in ds
    if x["question_type"] == "multi_choice"
    and x.get("decoded_image", None) is not None
    and x.get("choices", None) is not None
]

print(f"MathVista MCQ samples: {len(samples)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--max_failures", type=int, default=-1)
    args = parser.parse_args()

    preds = pd.read_csv(args.pred_csv)
    preds["correct"] = preds["correct"].astype(str).str.lower().isin(["true", "1"])

    wrong = preds[~preds["correct"]].copy()
    wrong = wrong.reset_index(drop=False).rename(columns={"index": "csv_row"})

    if args.max_failures > 0:
        wrong = wrong.head(args.max_failures)

    print(f"Wrong predictions to tag: {len(wrong)}")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "model",
        "dataset",
        "idx",
        "ground_truth",
        "prediction",
        "failure_type",
        "confidence",
        "brief_reason",
        "raw_output",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for _, row in wrong.iterrows():
            idx = int(row["idx"]) if "idx" in row and pd.notna(row["idx"]) else int(row["csv_row"])
            sample = samples[idx]

            gt = row["ground_truth"]
            pred = row["prediction"]

            prompt = make_prompt(
                query=sample["query"],
                choices=sample["choices"],
                gt=gt,
                pred=pred,
                metadata=sample.get("metadata", ""),
            )

            image_url = pil_to_data_url(sample["decoded_image"])

            print(
                f"Tagging MathVista idx={idx}, model={args.model_name}, "
                f"gt={gt}, pred={pred}"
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
                    "failure_type": "multi_step_reasoning_failure",
                    "confidence": 0.0,
                    "brief_reason": raw,
                }

            ft = parsed.get("failure_type", "multi_step_reasoning_failure")
            if ft not in FAILURE_TYPES:
                ft = "multi_step_reasoning_failure"

            writer.writerow({
                "model": args.model_name,
                "dataset": "mathvista",
                "idx": idx,
                "ground_truth": gt,
                "prediction": pred,
                "failure_type": ft,
                "confidence": parsed.get("confidence", ""),
                "brief_reason": parsed.get("brief_reason", ""),
                "raw_output": raw,
            })
            f.flush()

    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()