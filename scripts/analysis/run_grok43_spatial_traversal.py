import argparse
import base64
import csv
import os
import re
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

OPENROUTER_MODEL = "x-ai/grok-4.3"
MODEL_LABEL = "Grok-4.3"
MODEL_SHORT = "grok43"

PERTURB_CHOICES = [
    "clean",
    "topdown",
    "bottomup",
    "lefttoright",
    "righttoleft",
]

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def strengthen_prompt(prompt):
    return prompt + """

Answer only.

Format:
FINAL_ANSWER: X

Rules:
- X must be only one valid option letter unless the question explicitly has multiple correct answers.
- For multiple-answer questions, use concatenated letters only, e.g. AC or BCD.
- No explanation.
"""


def query_grok(prompt, image, retries=3):
    data_url = pil_to_data_url(image)
    last_err = None

    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=OPENROUTER_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                temperature=0,
                max_tokens=32,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))

    raise RuntimeError(last_err)


def extract_answer_only(raw, valid_letters, qtype=None):
    text = str(raw).strip().upper()

    if text.startswith("ERROR:"):
        return "ERROR"

    patterns = [
        r"FINAL_ANSWER\s*[:\-]\s*([A-J]+)",
        r"FINAL ANSWER\s*[:\-]\s*([A-J]+)",
        r"ANSWER\s*[:\-]\s*([A-J]+)",
        r"OPTION\s*[:\-]?\s*([A-J])",
    ]

    for pat in patterns:
        m = re.search(pat, text)
        if m:
            ans = m.group(1)
            letters = [ch for ch in ans if ch in valid_letters]
            if letters:
                if qtype == "MCQ-Multiple":
                    return "".join(sorted(set(letters)))
                return letters[0]

    tokens = re.findall(r"\b[A-J]\b", text)
    filtered = [t for t in tokens if t in valid_letters]

    if filtered:
        if qtype == "MCQ-Multiple":
            return "".join(sorted(set(filtered)))
        return filtered[0]

    compact = re.sub(r"[^A-J]", "", text)
    letters = [ch for ch in compact if ch in valid_letters]

    if letters and len(compact) <= 6:
        if qtype == "MCQ-Multiple":
            return "".join(sorted(set(letters)))
        return letters[0]

    return "UNKNOWN"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["scienceqa", "mmjee", "mathvista"])
    parser.add_argument("--perturb_type", required=True, choices=PERTURB_CHOICES)
    parser.add_argument("--severity", required=True)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument(
        "--out_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/grok43_spatial_traversal",
    )
    args = parser.parse_args()

    tag = severity_tag(args.perturb_type, args.severity)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"{MODEL_SHORT}_{args.dataset}_{tag}.csv"
    summary_csv = out_dir / f"{MODEL_SHORT}_{args.dataset}_{tag}_summary.csv"

    rows_data = load_dataset_rows(args.dataset)
    if args.max_samples > 0:
        rows_data = rows_data[:args.max_samples]

    rows = []
    correct = 0
    total = 0
    error_count = 0
    unknown_count = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(rows_data):
        img = perturb_image(sample["image"], args.perturb_type, args.severity)

        prompt = make_prompt(
            args.dataset,
            sample["question"],
            sample["choices"],
            sample.get("question_type"),
        )
        prompt = strengthen_prompt(prompt)

        start = time.perf_counter()

        try:
            raw = query_grok(prompt, img)
        except Exception as e:
            raw = f"ERROR: {repr(e)}"

        latency = time.perf_counter() - start

        answer_text = extract_answer_only(
            raw,
            sample["valid_letters"],
            sample.get("question_type"),
        )

        if answer_text == "ERROR":
            pred = "ERROR"
            error_count += 1
        elif answer_text == "UNKNOWN":
            pred = "UNKNOWN"
            unknown_count += 1
        else:
            pred = parse_prediction(
                args.dataset,
                answer_text,
                sample["valid_letters"],
                sample.get("question_type"),
            )

        ok = pred == sample["ground_truth"]
        correct += int(ok)
        total += 1

        rows.append({
            "idx": idx,
            "model": MODEL_LABEL,
            "model_id": OPENROUTER_MODEL,
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "ground_truth": sample["ground_truth"],
            "prediction": pred,
            "answer_text": answer_text,
            "correct": ok,
            "latency_sec": latency,
            "raw_output": raw,
            "question_type": sample.get("question_type", ""),
            "metadata": sample.get("metadata", ""),
        })

        print(
            f"[{idx+1}/{len(rows_data)}] {args.dataset} {tag} "
            f"raw={raw[:100]!r} answer={answer_text} "
            f"pred={pred} gt={sample['ground_truth']} correct={ok}"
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
            "model", "model_id", "dataset", "perturb_type", "severity", "perturbation",
            "num_questions", "correct", "accuracy", "accuracy_percent",
            "num_errors", "num_unknown",
            "benchmark_time_sec", "avg_latency_sec",
        ])
        writer.writeheader()
        writer.writerow({
            "model": MODEL_LABEL,
            "model_id": OPENROUTER_MODEL,
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": correct / total * 100 if total else 0,
            "num_errors": error_count,
            "num_unknown": unknown_count,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Accuracy: {correct}/{total} = {correct/total if total else 0:.4f}")
    print(f"Errors: {error_count}, Unknown: {unknown_count}")
    print("=" * 80)


if __name__ == "__main__":
    main()
