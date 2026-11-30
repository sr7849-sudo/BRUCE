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
    "blur",
    "rotate",
    "contrast",
    "crop",
    # cumulative real-crop traversal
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["scienceqa", "mathvista", "mmjee"])
    parser.add_argument("--perturb_type", required=True, choices=PERTURB_CHOICES)
    parser.add_argument("--severity", required=True)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument(
        "--out_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/perturb_scaling",
    )
    args = parser.parse_args()

    tag = severity_tag(args.perturb_type, args.severity)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"gpt41_{args.dataset}_{tag}.csv"
    summary_csv = out_dir / f"gpt41_{args.dataset}_{tag}_summary.csv"

    print(f"Loading dataset: {args.dataset}")
    print(f"Perturbation: {args.perturb_type}")
    print(f"Severity: {args.severity}")
    print(f"Tag: {tag}")

    rows_data = load_dataset_rows(args.dataset)

    if args.max_samples > 0:
        rows_data = rows_data[:args.max_samples]

    rows = []
    correct = 0
    total = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(rows_data):
        img = perturb_image(sample["image"], args.perturb_type, args.severity)

        prompt = make_prompt(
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
                max_output_tokens=16,
            )
            raw = resp.output_text.strip()
        except Exception as e:
            raw = f"ERROR: {e}"

        latency = time.perf_counter() - start

        pred = parse_prediction(
            args.dataset,
            raw,
            sample["valid_letters"],
            sample.get("question_type"),
        )

        ok = pred == sample["ground_truth"]

        correct += int(ok)
        total += 1

        rows.append(
            {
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
                "question_type": sample.get("question_type", ""),
                "metadata": sample.get("metadata", ""),
            }
        )

        print(
            f"[{idx+1}/{len(rows_data)}] "
            f"{tag} pred={pred} gt={sample['ground_truth']} correct={ok}"
        )

    benchmark_time = time.perf_counter() - start_all

    if not rows:
        raise RuntimeError("No rows were evaluated. Check dataset loading or max_samples.")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "dataset",
                "perturb_type",
                "severity",
                "perturbation",
                "num_questions",
                "correct",
                "accuracy",
                "accuracy_percent",
                "benchmark_time_sec",
                "avg_latency_sec",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "model": "GPT-4.1",
                "dataset": args.dataset,
                "perturb_type": args.perturb_type,
                "severity": args.severity,
                "perturbation": tag,
                "num_questions": total,
                "correct": correct,
                "accuracy": correct / total if total else 0,
                "accuracy_percent": correct / total * 100 if total else 0,
                "benchmark_time_sec": benchmark_time,
                "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
            }
        )

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Accuracy: {correct}/{total} = {correct/total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()