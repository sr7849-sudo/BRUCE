import argparse
import csv
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from PIL import ImageEnhance, ImageFilter
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

MODEL_NAME = "llava-hf/llava-v1.6-mistral-7b-hf"


def perturb_image(img, perturbation):
    img = img.convert("RGB")

    if perturbation == "clean":
        return img
    if perturbation == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if perturbation == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(0.45)
    if perturbation == "rotate":
        return img.rotate(8, expand=True, fillcolor=(255, 255, 255))
    if perturbation == "crop":
        w, h = img.size
        frac = 0.08
        cropped = img.crop((int(w*frac), int(h*frac), int(w*(1-frac)), int(h*(1-frac))))
        return cropped.resize((w, h))

    raise ValueError(f"Unknown perturbation: {perturbation}")


def parse_pred(raw, valid_letters):
    text = str(raw).strip().upper()

    if "ASSISTANT:" in text:
        text = text.split("ASSISTANT:")[-1].strip()

    if text in valid_letters:
        return text

    m = re.search(r"\b([A-Z])\b", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    for ch in text:
        if ch in valid_letters:
            return ch

    return "UNKNOWN"


def make_prompt(question, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    return f"""
Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{opts}

Output only the correct option letter.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perturbation", required=True, choices=["clean", "blur", "low_contrast", "crop", "rotate"])
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--out_dir", default="/scratch/sr7849/vlm_chem_eval/outputs/robustness")
    args = parser.parse_args()

    out_csv = Path(args.out_dir) / f"llava_scienceqa_{args.perturbation}.csv"
    summary_path = out_csv.with_name(f"llava_scienceqa_{args.perturbation}_summary.csv")

    print("Loading ScienceQA...")
    ds = load_dataset("derek-thomas/ScienceQA", split="test")

    data = [
        x for x in ds
        if str(x["topic"]).lower() == "chemistry"
        and x.get("image", None) is not None
    ]

    if args.max_samples > 0:
        data = data[:args.max_samples]

    print(f"ScienceQA Chemistry image questions: {len(data)}")
    print(f"Perturbation: {args.perturbation}")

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

    for idx, sample in enumerate(data):
        image = perturb_image(sample["image"], args.perturbation)
        question = sample["question"]
        choices = sample["choices"]

        gt = chr(65 + int(sample["answer"]))
        valid_letters = [chr(65+i) for i in range(len(choices))]

        prompt_text = make_prompt(question, choices)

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
            images=image,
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

        raw = processor.decode(
            output[0],
            skip_special_tokens=True,
        )

        pred = parse_pred(raw, valid_letters)
        ok = pred == gt

        correct += int(ok)
        total += 1

        output_tokens_est = output.shape[-1] - inputs["input_ids"].shape[-1]

        rows.append({
            "idx": idx,
            "model": "LLaVA-NeXT-Mistral-7B",
            "dataset": "ScienceQA-Chemistry",
            "perturbation": args.perturbation,
            "ground_truth": gt,
            "prediction": pred,
            "correct": ok,
            "raw_output": raw,
            "latency_sec": latency,
            "output_tokens_est": int(output_tokens_est),
            "tokens_per_sec_est": float(output_tokens_est / latency) if latency > 0 else 0,
            "question": question,
            "choices": " | ".join(choices),
        })

        print(f"[{idx+1}/{len(data)}] {args.perturbation} pred={pred} gt={gt} correct={ok}")

    benchmark_time = time.perf_counter() - start_all

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "dataset", "perturbation", "num_questions", "correct",
            "accuracy", "accuracy_percent", "model_load_time_sec",
            "benchmark_time_sec", "avg_latency_sec",
            "peak_vram_allocated_gb", "peak_vram_reserved_gb",
            "avg_tokens_per_sec_est",
        ])
        writer.writeheader()
        writer.writerow({
            "model": "LLaVA-NeXT-Mistral-7B",
            "dataset": "ScienceQA-Chemistry",
            "perturbation": args.perturbation,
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
    print(f"Saved summary: {summary_path}")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {correct / total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()