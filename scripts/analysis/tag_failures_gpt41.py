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
    "ocr_or_visual_parsing",
    "diagram_graph_interpretation",
    "molecular_structure_reasoning",
    "symbolic_reasoning",
    "numerical_reasoning",
    "chemistry_concept_error",
    "distractor_confusion",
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
        "failure_type": "chemistry_concept_error",
        "confidence": 0.5,
        "brief_reason": "parse_failed",
    }


def load_scienceqa_samples():
    ds = load_dataset("derek-thomas/ScienceQA", split="test")

    return [
        x for x in ds
        if str(x["topic"]).lower() == "chemistry"
        and x.get("image", None) is not None
    ]


def load_mmjee_samples():
    ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

    return [
        x for x in ds
        if x["subject"] == "Chemistry"
        and x["language"] == "English"
        and x["requires_image"] is True
        and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
    ]


def make_scienceqa_prompt(sample, gt, pred):
    question = sample["question"]
    choices = sample["choices"]

    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )

    types = "\n".join([f"- {x}" for x in FAILURE_TYPES])

    return f"""You are analyzing a failed chemistry VLM prediction.

Question:
{question}

Options:
{opts}

Ground truth: {gt}
Model prediction: {pred}

Classify the main failure type using exactly one label from:
{types}

Return ONLY valid JSON:
{{
  "failure_type": "label",
  "confidence": 0.0,
  "brief_reason": "short reason"
}}
"""


def make_mmjee_prompt(sample, gt, pred):
    types = "\n".join([f"- {x}" for x in FAILURE_TYPES])

    return f"""You are analyzing a failed chemistry VLM prediction.

The question and answer options are contained in the image.

Question type: {sample["question_type"]}
Ground truth: {gt}
Model prediction: {pred}

Classify the main failure type using exactly one label from:
{types}

Return ONLY valid JSON:
{{
  "failure_type": "label",
  "confidence": 0.0,
  "brief_reason": "short reason"
}}
"""


def get_sample_for_row(row, samples):
    """
    Works for CSVs that have idx from filtered benchmark order.
    Falls back to CSV row order.
    """
    if "idx" in row and pd.notna(row["idx"]):
        idx = int(row["idx"])
        if 0 <= idx < len(samples):
            return samples[idx], idx

    csv_row = int(row["csv_row"])
    return samples[csv_row], csv_row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["scienceqa", "mmjee"])
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--model_name", required=True)
    args = parser.parse_args()

    print("Loading predictions...")
    preds = pd.read_csv(args.pred_csv)

    preds["correct"] = (
        preds["correct"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    )

    wrong = preds[~preds["correct"]].copy()
    wrong = wrong.reset_index(drop=False).rename(columns={"index": "csv_row"})

    print(f"Wrong predictions: {len(wrong)}")

    print("Loading dataset samples...")
    if args.dataset == "scienceqa":
        samples = load_scienceqa_samples()
    else:
        samples = load_mmjee_samples()

    print(f"Loaded samples: {len(samples)}")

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
            sample, idx = get_sample_for_row(row, samples)

            gt = row["ground_truth"]
            pred = row["prediction"]

            if args.dataset == "scienceqa":
                prompt = make_scienceqa_prompt(sample, gt, pred)
            else:
                prompt = make_mmjee_prompt(sample, gt, pred)

            image_url = pil_to_data_url(sample["image"])

            print(
                f"Tagging {args.dataset} idx={idx}, "
                f"model={args.model_name}, gt={gt}, pred={pred}"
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
                    "failure_type": "chemistry_concept_error",
                    "confidence": 0.0,
                    "brief_reason": raw,
                }

            ft = parsed.get("failure_type", "chemistry_concept_error")
            if ft not in FAILURE_TYPES:
                ft = "chemistry_concept_error"

            writer.writerow({
                "model": args.model_name,
                "dataset": args.dataset,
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