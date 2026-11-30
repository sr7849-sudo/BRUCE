import argparse
import csv
import re
import numpy as np
import time
from pathlib import Path

import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from perturb_scaling_utils import (
    load_dataset_rows,
    make_prompt,
    parse_prediction,
    perturb_image,
    severity_tag,
)

MODEL_PATH = str(Path("/scratch") / Path.home().name / "models/ChemVLM-8B")
MODEL_LABEL = "ChemVLM-8B"
MODEL_SHORT = "chemvlm8b"

PERTURB_CHOICES = [
    "clean",
    "blur",
    "rotate",
    "contrast",
    "crop",
    "topdown",
    "bottomup",
    "lefttoright",
    "righttoleft",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image_tensor(image, device):
    transform = build_transform()
    pixel_values = torch.stack([transform(image)])
    return pixel_values.to(torch.bfloat16).to(device)

def strengthen_prompt(prompt):
    return prompt + """

Briefly explain your reasoning using the visible image evidence in 1-2 sentences.
Then provide the final answer.

You must respond in exactly this format:
REASONING: <brief visual reasoning>
FINAL_ANSWER: X

Rules:
- Use only valid option letters from the question.
- For single-answer questions, return exactly one capital letter.
- For multiple-answer questions, return only concatenated capital letters, e.g., AC or BCD.
- Do not include option text after FINAL_ANSWER.
"""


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

    compact = re.sub(r"[^A-J]", "", text)
    letters = [ch for ch in compact if ch in valid_letters]

    if letters and len(compact) <= 5:
        if qtype == "MCQ-Multiple":
            return "".join(sorted(set(letters)))
        return letters[0]

    tokens = re.findall(r"\b[A-J]\b", text)
    filtered = [t for t in tokens if t in valid_letters]

    if filtered:
        if qtype == "MCQ-Multiple":
            return "".join(sorted(set(filtered)))
        return filtered[0]

    return "UNKNOWN"

def extract_reasoning(raw):
    text = str(raw).strip()

    if "REASONING:" in text and "FINAL_ANSWER:" in text:
        return text.split("REASONING:", 1)[1].split("FINAL_ANSWER:", 1)[0].strip()

    if "FINAL_ANSWER:" in text:
        return text.split("FINAL_ANSWER:", 1)[0].strip()

    return text


def chemvlm_chat(model, tokenizer, image, prompt):
    device = next(model.parameters()).device
    pixel_values = load_image_tensor(image, device)

    generation_config = {
        "max_new_tokens": 32,
        "do_sample": False,
        "temperature": 0.0,
    }

    response = model.chat(
        tokenizer,
        pixel_values,
        prompt,
        generation_config=generation_config,
    )

    return str(response).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["scienceqa", "mathvista", "mmjee"])
    parser.add_argument("--perturb_type", required=True, choices=PERTURB_CHOICES)
    parser.add_argument("--severity", required=True)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument(
        "--out_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/spatial_reasoning_diagnostics",
    )
    args = parser.parse_args()

    tag = severity_tag(args.perturb_type, args.severity)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"{MODEL_SHORT}_{args.dataset}_{tag}.csv"
    summary_csv = out_dir / f"{MODEL_SHORT}_{args.dataset}_{tag}_summary.csv"

    print(f"Loading dataset: {args.dataset}")
    rows_data = load_dataset_rows(args.dataset)

    if args.max_samples > 0:
        rows_data = rows_data[:args.max_samples]

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
    )

    print("Loading ChemVLM model...")
    model_load_start = time.perf_counter()

    model = AutoModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval().cuda()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model_load_time = time.perf_counter() - model_load_start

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
            raw = chemvlm_chat(model, tokenizer, img, prompt)
        except Exception as e:
            raw = f"ERROR: {e}"

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latency = time.perf_counter() - start

        answer_text = extract_answer_only(
            raw,
            sample["valid_letters"],
            sample.get("question_type"),
        )
        reasoning = extract_reasoning(raw)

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
            "model_id": MODEL_PATH,
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "ground_truth": sample["ground_truth"],
            "prediction": pred,
            "answer_text": answer_text,
            "correct": ok,
            "reasoning": reasoning,
            "latency_sec": latency,
            "raw_output": raw,
            "question_type": sample.get("question_type", ""),
            "metadata": sample.get("metadata", ""),
        })

        print(
            f"[{idx+1}/{len(rows_data)}] {args.dataset} {tag} "
            f"raw={raw[:80]!r} answer={answer_text} "
            f"pred={pred} gt={sample['ground_truth']} correct={ok}"
        )

    benchmark_time = time.perf_counter() - start_all

    peak_vram_gb = 0.0
    peak_reserved_gb = 0.0

    if torch.cuda.is_available():
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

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
            "model_load_time_sec", "benchmark_time_sec", "avg_latency_sec",
            "peak_vram_allocated_gb", "peak_vram_reserved_gb",
        ])
        writer.writeheader()
        writer.writerow({
            "model": MODEL_LABEL,
            "model_id": MODEL_PATH,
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
            "model_load_time_sec": model_load_time,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
            "peak_vram_allocated_gb": peak_vram_gb,
            "peak_vram_reserved_gb": peak_reserved_gb,
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Accuracy: {correct}/{total} = {correct/total if total else 0:.4f}")
    print(f"Errors: {error_count}, Unknown: {unknown_count}")
    print("=" * 80)


if __name__ == "__main__":
    main()