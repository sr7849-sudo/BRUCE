import argparse
import csv
import math
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

PROMPTS = {
    "p1_direct": """<image>
Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{choices}

Output only the correct option letter.

Answer:""",

    "p2_zero_shot_cot": """<image>
Solve the chemistry problem carefully using the image.

Question:
{question}

Options:
{choices}

Think step-by-step internally before selecting the final answer.

Output only the final answer letter.

Answer:""",

    "p3_expert_persona": """<image>
You are a PhD-level chemistry expert specializing in scientific visual reasoning.

Analyze the image and chemistry concepts carefully.

Question:
{question}

Options:
{choices}

Output only the correct answer letter.

Answer:""",

    "p4_rationale_fewshot": """<image>
Example:

Question:
A hydrocarbon contains a carbon-carbon double bond. Which functional group classification best matches this molecule?

Options:
A. Alkane
B. Alkene
C. Alkyne
D. Alcohol

Reasoning:
A carbon-carbon double bond is characteristic of an alkene.

Answer: B

Now solve the following chemistry problem using the image.

Question:
{question}

Options:
{choices}

Think through the chemistry reasoning internally.

Output only the final answer letter.

Answer:""",

    "p5_criteria_scaffold": """<image>
You are answering a chemistry visual question.

Before choosing, inspect the image for:
- molecular structure and bonding
- functional groups
- reaction arrows or products
- graphs, labels, tables, or equations
- numerical values and units

Use these visual cues to select the correct option.

Question:
{question}

Options:
{choices}

Output only the correct option letter.

Answer:""",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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


def parse_pred(text, valid_letters):
    text = str(text).strip().upper()

    if text in valid_letters:
        return text

    m = re.search(r"\b([A-Z])\b", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    for ch in text:
        if ch in valid_letters:
            return ch

    return "UNKNOWN"


def entropy(preds):
    counts = Counter(preds)
    total = sum(counts.values())

    h = 0.0
    for c in counts.values():
        p = c / total
        h -= p * math.log2(p)

    max_h = math.log2(len(counts)) if len(counts) > 1 else 1.0
    return h, h / max_h if max_h > 0 else 0.0, len(counts)


def make_prompt(prompt_id, question, choices):
    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )
    return PROMPTS[prompt_id].format(question=question, choices=opts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_id", required=True, choices=list(PROMPTS.keys()))
    parser.add_argument(
        "--out_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/prompt_ablation",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"internvl_scienceqa_chemistry_{args.prompt_id}.csv"
    summary_csv = out_dir / f"internvl_scienceqa_chemistry_{args.prompt_id}_summary.csv"

    print("Loading ScienceQA...")
    ds = load_dataset("derek-thomas/ScienceQA", split="test")

    chem = [
        x for x in ds
        if str(x["topic"]).lower() == "chemistry"
        and x.get("image", None) is not None
    ]

    print(f"ScienceQA Chemistry image questions: {len(chem)}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_fast=False,
    )

    print("Loading model...")
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        trust_remote_code=True,
    ).eval().cuda()

    generation_config = dict(
        max_new_tokens=8,
        do_sample=False,
    )

    rows = []
    correct = 0
    total = 0

    torch.cuda.reset_peak_memory_stats()
    benchmark_start = time.perf_counter()

    for idx, sample in enumerate(chem):
        question = sample["question"]
        choices = sample["choices"]

        gt = chr(65 + int(sample["answer"]))
        valid_letters = [chr(65+i) for i in range(len(choices))]

        prompt = make_prompt(args.prompt_id, question, choices)
        pixel_values = load_image(sample["image"]).to(torch.bfloat16).cuda()

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.no_grad():
            raw = model.chat(
                tokenizer,
                pixel_values,
                prompt,
                generation_config,
            ).strip()

        torch.cuda.synchronize()
        latency = time.perf_counter() - start

        pred = parse_pred(raw, valid_letters)
        ok = pred == gt

        correct += int(ok)
        total += 1

        output_tokens_est = len(tokenizer.encode(raw, add_special_tokens=False))

        print(
            f"[{idx+1}/{len(chem)}] prompt={args.prompt_id} "
            f"pred={pred} gt={gt} correct={ok} latency={latency:.3f}s"
        )

        rows.append({
            "idx": idx,
            "prompt_id": args.prompt_id,
            "question": question,
            "ground_truth": gt,
            "prediction": pred,
            "raw_output": raw,
            "correct": ok,
            "latency_sec": latency,
            "output_tokens_est": output_tokens_est,
            "choices": " | ".join(choices),
        })

    benchmark_time = time.perf_counter() - benchmark_start
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    preds = [r["prediction"] for r in rows]
    h, norm_h, unique_preds = entropy(preds)

    avg_latency = sum(r["latency_sec"] for r in rows) / len(rows)
    avg_output_tokens = sum(r["output_tokens_est"] for r in rows) / len(rows)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model",
            "prompt_id",
            "num_questions",
            "correct",
            "accuracy",
            "accuracy_percent",
            "unique_predictions",
            "entropy",
            "normalized_entropy",
            "benchmark_time_sec",
            "avg_latency_sec",
            "avg_output_tokens",
            "peak_vram_allocated_gb",
            "peak_vram_reserved_gb",
        ])
        writer.writeheader()
        writer.writerow({
            "model": "InternVL2.5-8B",
            "prompt_id": args.prompt_id,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": (correct / total * 100) if total else 0,
            "unique_predictions": unique_preds,
            "entropy": h,
            "normalized_entropy": norm_h,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": avg_latency,
            "avg_output_tokens": avg_output_tokens,
            "peak_vram_allocated_gb": peak_vram_gb,
            "peak_vram_reserved_gb": peak_reserved_gb,
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Prompt: {args.prompt_id}")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {correct / total if total else 0:.4f}")
    print(f"Avg latency: {avg_latency:.3f}s")
    print(f"Entropy: {h:.3f}")
    print(f"Norm entropy: {norm_h:.3f}")
    print("=" * 80)


if __name__ == "__main__":
    main()