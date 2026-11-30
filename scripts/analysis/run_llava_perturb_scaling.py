import argparse
import csv
import time
from pathlib import Path

import torch
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

from perturb_scaling_utils import (
    load_dataset_rows,
    make_prompt,
    parse_prediction,
    perturb_image,
    severity_tag,
)

MODEL_NAME = "llava-hf/llava-v1.6-mistral-7b-hf"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["scienceqa", "mathvista", "mmjee"])
    parser.add_argument("--perturb_type", required=True, choices=["clean", "blur", "rotate", "contrast", "crop"])
    parser.add_argument("--severity", required=True)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--out_dir", default="/scratch/sr7849/vlm_chem_eval/outputs/perturb_scaling")
    args = parser.parse_args()

    tag = severity_tag(args.perturb_type, args.severity)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"llava_{args.dataset}_{tag}.csv"
    summary_csv = out_dir / f"llava_{args.dataset}_{tag}_summary.csv"

    print(f"Loading dataset: {args.dataset}")
    rows_data = load_dataset_rows(args.dataset)

    if args.max_samples > 0:
        rows_data = rows_data[:args.max_samples]

    print("Loading processor...")
    processor = LlavaNextProcessor.from_pretrained(MODEL_NAME)

    print("Loading model...")
    model_load_start = time.perf_counter()

    model = LlavaNextForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).eval().cuda()

    torch.cuda.synchronize()
    model_load_time = time.perf_counter() - model_load_start

    torch.cuda.reset_peak_memory_stats()

    rows = []
    correct = 0
    total = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(rows_data):
        img = perturb_image(sample["image"], args.perturb_type, args.severity)

        prompt_text = make_prompt(
            args.dataset,
            sample["question"],
            sample["choices"],
            sample.get("question_type"),
        )

        conversation = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }]

        prompt = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=prompt,
            images=img,
            return_tensors="pt",
        )

        inputs = {
            k: (
                v.to("cuda", torch.float16)
                if v.dtype == torch.float
                else v.to("cuda")
            )
            for k, v in inputs.items()
        }

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
            )

        torch.cuda.synchronize()
        latency = time.perf_counter() - start

        raw = processor.decode(output[0], skip_special_tokens=True)

        pred = parse_prediction(
            args.dataset,
            raw,
            sample["valid_letters"],
            sample.get("question_type"),
        )

        ok = pred == sample["ground_truth"]

        correct += int(ok)
        total += 1

        output_tokens_est = output.shape[-1] - inputs["input_ids"].shape[-1]

        rows.append({
            "idx": idx,
            "model": "LLaVA-NeXT-Mistral-7B",
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "ground_truth": sample["ground_truth"],
            "prediction": pred,
            "correct": ok,
            "latency_sec": latency,
            "output_tokens_est": int(output_tokens_est),
            "tokens_per_sec_est": float(output_tokens_est / latency) if latency > 0 else 0,
            "raw_output": raw,
            "question_type": sample.get("question_type", ""),
            "metadata": sample.get("metadata", ""),
        })

        print(f"[{idx+1}/{len(rows_data)}] {tag} pred={pred} gt={sample['ground_truth']} correct={ok}")

    benchmark_time = time.perf_counter() - start_all

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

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
            "model": "LLaVA-NeXT-Mistral-7B",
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