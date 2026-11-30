import argparse
import csv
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

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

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


def build_transform(input_size=448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image(img):
    transform = build_transform()
    return torch.stack([transform(img)])


def make_reasoning_prompt(dataset, question, choices, qtype=None):
    base_prompt = make_prompt(dataset, question, choices, qtype)
    return f"""{base_prompt}

Before giving the final answer, briefly explain your reasoning using the visible image evidence.

Use this exact output format:

REASONING: <brief reasoning>
FINAL_ANSWER: <option letter or letters>
"""


def extract_final_answer(raw):
    text = str(raw)
    if "FINAL_ANSWER:" in text:
        return text.split("FINAL_ANSWER:", 1)[1].strip().splitlines()[0].strip()
    return text.strip()


def extract_reasoning(raw):
    text = str(raw)
    if "REASONING:" in text and "FINAL_ANSWER:" in text:
        return text.split("REASONING:", 1)[1].split("FINAL_ANSWER:", 1)[0].strip()
    return text.strip()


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

    out_csv = out_dir / f"internvl_{args.dataset}_{tag}_reasoning_diagnostic.csv"
    summary_csv = out_dir / f"internvl_{args.dataset}_{tag}_reasoning_diagnostic_summary.csv"

    print(f"Loading dataset: {args.dataset}")
    rows_data = load_dataset_rows(args.dataset)

    if args.max_samples > 0:
        rows_data = rows_data[:args.max_samples]

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_fast=False,
    )

    print("Loading model...")
    model_load_start = time.perf_counter()

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        trust_remote_code=True,
    ).eval().cuda()

    torch.cuda.synchronize()
    model_load_time = time.perf_counter() - model_load_start

    generation_config = dict(max_new_tokens=220, do_sample=False)

    torch.cuda.reset_peak_memory_stats()

    rows = []
    correct = 0
    total = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(rows_data):
        img = perturb_image(sample["image"], args.perturb_type, args.severity)
        pixel_values = load_image(img).to(torch.bfloat16).cuda()

        prompt = make_reasoning_prompt(
            args.dataset,
            sample["question"],
            sample["choices"],
            sample.get("question_type"),
        )

        torch.cuda.synchronize()
        start = time.perf_counter()

        try:
            with torch.no_grad():
                raw = model.chat(
                    tokenizer,
                    pixel_values,
                    prompt,
                    generation_config,
                ).strip()
        except Exception as e:
            raw = f"ERROR: {e}"

        torch.cuda.synchronize()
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

        output_tokens_est = len(tokenizer.encode(raw, add_special_tokens=False))

        rows.append({
            "idx": idx,
            "model": "InternVL2.5-8B",
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "ground_truth": sample["ground_truth"],
            "prediction": pred,
            "correct": ok,
            "latency_sec": latency,
            "output_tokens_est": output_tokens_est,
            "tokens_per_sec_est": output_tokens_est / latency if latency > 0 else 0,
            "raw_output": raw,
            "reasoning": reasoning,
            "final_raw": final_raw,
            "question_type": sample.get("question_type", ""),
            "metadata": sample.get("metadata", ""),
        })

        print(
            f"[{idx+1}/{len(rows_data)}] {tag} "
            f"pred={pred} gt={sample['ground_truth']} correct={ok}"
        )

    benchmark_time = time.perf_counter() - start_all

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
            "model", "dataset", "perturb_type", "severity", "perturbation",
            "num_questions", "correct", "accuracy", "accuracy_percent",
            "model_load_time_sec", "benchmark_time_sec", "avg_latency_sec",
            "peak_vram_allocated_gb", "peak_vram_reserved_gb",
            "avg_tokens_per_sec_est",
        ])
        writer.writeheader()
        writer.writerow({
            "model": "InternVL2.5-8B",
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": correct / total * 100 if total else 0,
            "model_load_time_sec": model_load_time,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
            "peak_vram_allocated_gb": peak_vram_gb,
            "peak_vram_reserved_gb": peak_reserved_gb,
            "avg_tokens_per_sec_est": sum(r["tokens_per_sec_est"] for r in rows) / len(rows),
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Accuracy: {correct}/{total} = {correct/total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()