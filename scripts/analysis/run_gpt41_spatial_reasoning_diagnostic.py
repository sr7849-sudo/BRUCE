import argparse
import base64
import csv
import tempfile
import time
from pathlib import Path

from openai import OpenAI

from perturb_scaling_utils import (
    load_dataset_rows,
    make_prompt,
    parse_prediction,
    perturb_image,
    severity_tag,
)

client = OpenAI()
MODEL_NAME = "gpt-4.1"

PERTURB_CHOICES = [
    "clean",
    "topdown",
    "bottomup",
    "lefttoright",
    "righttoleft",
]


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def make_reasoning_prompt(dataset, question, choices, qtype=None):
    base_prompt = make_prompt(dataset, question, choices, qtype)

    return f"""{base_prompt}

Before giving the final answer, briefly explain your reasoning using the visible image evidence.

Use this exact output format:

REASONING: <brief reasoning>
FINAL_ANSWER: <option letter or letters>
"""


def make_reflection_prompt(dataset, raw_reasoning, pred, gt, qtype=None):
    return f"""A vision-language model answered this image-based question incorrectly.

Dataset: {dataset}
Question type: {qtype}
Model prediction: {pred}
Correct answer: {gt}

Model's original reasoning:
{raw_reasoning}

Explain specifically why the model may have gone wrong under the current cropped/perturbed image.
Focus on missing visual evidence, OCR/parsing mistakes, molecular/diagram misinterpretation, spatial grounding errors, or logical reasoning errors.

Use this exact output format:

FAILURE_EXPLANATION: <specific explanation>
FAILURE_TYPE: <one of: ocr_or_visual_parsing, visual_grounding_failure, geometric_reasoning_failure, symbolic_reasoning_failure, missing_context_due_to_crop, answer_parsing_failure, other>
"""


def extract_final_answer(raw):
    text = str(raw).strip()
    marker = "FINAL_ANSWER:"

    if marker in text:
        after = text.split(marker, 1)[1].strip()
        if after:
            return after.splitlines()[0].strip()

    # fallback: use full raw text if final answer marker is empty/missing
    return text


def extract_reasoning(raw):
    text = str(raw).strip()

    if "REASONING:" in text and "FINAL_ANSWER:" in text:
        reasoning = text.split("REASONING:", 1)[1].split("FINAL_ANSWER:", 1)[0].strip()
        return reasoning if reasoning else ""

    if "REASONING:" in text:
        reasoning = text.split("REASONING:", 1)[1].strip()
        return reasoning if reasoning else ""

    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["scienceqa", "mathvista", "mmjee"])
    parser.add_argument("--perturb_type", required=True, choices=PERTURB_CHOICES)
    parser.add_argument("--severity", required=True)
    parser.add_argument("--max_samples", type=int, default=10)
    parser.add_argument(
        "--out_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/spatial_reasoning_diagnostics",
    )
    args = parser.parse_args()

    tag = severity_tag(args.perturb_type, args.severity)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"gpt41_{args.dataset}_{tag}_reasoning_diagnostic.csv"
    summary_csv = out_dir / f"gpt41_{args.dataset}_{tag}_reasoning_diagnostic_summary.csv"

    rows_data = load_dataset_rows(args.dataset)

    if args.max_samples > 0:
        rows_data = rows_data[:args.max_samples]

    rows = []
    correct = 0
    total = 0
    reflected = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(rows_data):
        img = perturb_image(sample["image"], args.perturb_type, args.severity)

        prompt = make_reasoning_prompt(
            args.dataset,
            sample["question"],
            sample["choices"],
            sample.get("question_type"),
        )

        start = time.perf_counter()

        try:
            resp = client.responses.create(
                model=MODEL_NAME,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": pil_to_data_url(img)},
                        ],
                    }
                ],
                temperature=0,
                max_output_tokens=220,
            )
            raw = resp.output_text.strip()
        except Exception as e:
            raw = f"ERROR: {e}"

        latency = time.perf_counter() - start

        final_raw = extract_final_answer(raw)
        reasoning = extract_reasoning(raw)

        pred = parse_prediction(
            args.dataset,
            final_raw,
            sample["valid_letters"],
            sample.get("question_type"),
        )

        ok = pred == sample["ground_truth"]
        correct += int(ok)
        total += 1

        failure_explanation = ""
        failure_type = ""

        if not ok:
            reflected += 1
            reflection_prompt = make_reflection_prompt(
                args.dataset,
                raw,
                pred,
                sample["ground_truth"],
                sample.get("question_type"),
            )

            try:
                refl = client.responses.create(
                    model=MODEL_NAME,
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": reflection_prompt},
                                {"type": "input_image", "image_url": pil_to_data_url(img)},
                            ],
                        }
                    ],
                    temperature=0,
                    max_output_tokens=220,
                )
                reflection_raw = refl.output_text.strip()
            except Exception as e:
                reflection_raw = f"ERROR: {e}"

            failure_explanation = reflection_raw

            if "FAILURE_TYPE:" in reflection_raw:
                failure_type = reflection_raw.split("FAILURE_TYPE:", 1)[1].strip().splitlines()[0].strip()

        rows.append({
            "idx": idx,
            "model": "GPT-4.1",
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "ground_truth": sample["ground_truth"],
            "prediction": pred,
            "correct": ok,
            "latency_sec": latency,
            "raw_output": raw,
            "reasoning": reasoning,
            "final_raw": final_raw,
            "failure_explanation": failure_explanation,
            "failure_type": failure_type,
            "question_type": sample.get("question_type", ""),
            "metadata": sample.get("metadata", ""),
        })

        print(
            f"[{idx+1}/{len(rows_data)}] {tag} "
            f"pred={pred} gt={sample['ground_truth']} correct={ok} "
            f"failure_type={failure_type}"
        )

    benchmark_time = time.perf_counter() - start_all

    if not rows:
        raise RuntimeError("No rows evaluated.")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model",
            "dataset",
            "perturb_type",
            "severity",
            "perturbation",
            "num_questions",
            "correct",
            "accuracy",
            "accuracy_percent",
            "num_reflections",
            "benchmark_time_sec",
            "avg_latency_sec",
        ])
        writer.writeheader()
        writer.writerow({
            "model": "GPT-4.1",
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": correct / total * 100 if total else 0,
            "num_reflections": reflected,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Accuracy: {correct}/{total} = {correct/total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()