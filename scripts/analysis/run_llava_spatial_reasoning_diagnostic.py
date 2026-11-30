print("SCRIPT STARTED")
import argparse
import csv
import re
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
MODEL_LABEL = "LLaVA-NeXT-Mistral-7B"

PERTURB_CHOICES = [
    "clean",
    "topdown",
    "bottomup",
    "lefttoright",
    "righttoleft",
]


def make_reasoning_prompt(dataset, question, choices, qtype=None):
    base_prompt = make_prompt(dataset, question, choices, qtype)

    return base_prompt + """

Briefly explain your reasoning using the visible image evidence in 1-2 sentences.
Then provide the final answer.

Use exactly this format:
REASONING: <brief visual reasoning>
FINAL_ANSWER: X

Rules:
- Use only valid option letters from the question.
- For single-answer questions, return exactly one capital letter.
- For multiple-answer questions, return only concatenated capital letters, e.g., AC or BCD.
- Do not include option text after FINAL_ANSWER.
"""


def extract_reasoning(raw):
    text = str(raw).strip()

    if "REASONING:" in text and "FINAL_ANSWER:" in text:
        return text.split("REASONING:", 1)[1].split("FINAL_ANSWER:", 1)[0].strip()

    if "FINAL_ANSWER:" in text:
        return text.split("FINAL_ANSWER:", 1)[0].strip()

    return text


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


def clean_llava_output(raw, prompt_text):
    text = str(raw).strip()

    # LLaVA decode often includes the full prompt. Keep the part after ASSISTANT if present.
    if "ASSISTANT:" in text:
        text = text.split("ASSISTANT:", 1)[1].strip()

    # If prompt leaked, try to keep only model-generated section.
    if "FINAL_ANSWER:" in text:
        before, after = text.rsplit("FINAL_ANSWER:", 1)
        reasoning_part = before
        if "REASONING:" in reasoning_part:
            reasoning_part = reasoning_part.rsplit("REASONING:", 1)[-1]
            return f"REASONING: {reasoning_part.strip()}\nFINAL_ANSWER: {after.strip()}"

    return text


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

    out_csv = out_dir / f"llava_{args.dataset}_{tag}_reasoning_diagnostic.csv"
    summary_csv = out_dir / f"llava_{args.dataset}_{tag}_reasoning_diagnostic_summary.csv"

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
    error_count = 0
    unknown_count = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(rows_data):
        img = perturb_image(sample["image"], args.perturb_type, args.severity)

        prompt_text = make_reasoning_prompt(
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

        try:
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=180,
                    do_sample=False,
                )

            raw_full = processor.decode(output[0], skip_special_tokens=True)
            raw = clean_llava_output(raw_full, prompt_text)

        except Exception as e:
            raw_full = f"ERROR: {e}"
            raw = raw_full

        torch.cuda.synchronize()
        latency = time.perf_counter() - start

        reasoning = extract_reasoning(raw)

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

        output_tokens_est = output.shape[-1] - inputs["input_ids"].shape[-1] if "output" in locals() else 0

        rows.append({
            "idx": idx,
            "model": MODEL_LABEL,
            "dataset": args.dataset,
            "perturb_type": args.perturb_type,
            "severity": args.severity,
            "perturbation": tag,
            "ground_truth": sample["ground_truth"],
            "prediction": pred,
            "answer_text": answer_text,
            "correct": ok,
            "latency_sec": latency,
            "output_tokens_est": int(output_tokens_est),
            "tokens_per_sec_est": float(output_tokens_est / latency) if latency > 0 else 0,
            "raw_output": raw,
            "reasoning": reasoning,
            "question_type": sample.get("question_type", ""),
            "metadata": sample.get("metadata", ""),
        })

        print(
            f"[{idx+1}/{len(rows_data)}] {tag} "
            f"answer={answer_text} pred={pred} gt={sample['ground_truth']} correct={ok}"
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
            "num_errors", "num_unknown",
            "model_load_time_sec", "benchmark_time_sec", "avg_latency_sec",
            "peak_vram_allocated_gb", "peak_vram_reserved_gb",
            "avg_tokens_per_sec_est",
        ])
        writer.writeheader()
        writer.writerow({
            "model": MODEL_LABEL,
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
            "avg_tokens_per_sec_est": sum(r["tokens_per_sec_est"] for r in rows) / len(rows),
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Accuracy: {correct}/{total} = {correct/total if total else 0:.4f}")
    print(f"Errors: {error_count}, Unknown: {unknown_count}")
    print("=" * 80)


if __name__ == "__main__":
    main()