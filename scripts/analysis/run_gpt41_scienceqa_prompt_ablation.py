import argparse
import base64
import csv
import math
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

PROMPTS = {
    "p1_direct": """Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{choices}

Output only the correct option letter.""",

    "p2_zero_shot_cot": """Solve the chemistry problem step-by-step internally using the image.

Question:
{question}

Options:
{choices}

Think carefully step-by-step before selecting the final answer.

Output only the final answer letter.""",

    "p3_expert_persona": """You are a PhD-level chemistry expert specializing in scientific visual reasoning.

Analyze the image and chemistry concepts carefully.

Question:
{question}

Options:
{choices}

Output only the correct answer letter.""",

    "p4_rationale_fewshot": """Example:

Question:
A hydrocarbon contains a carbon-carbon double bond. Which functional group classification best matches this molecule?

Options:
A. Alkane
B. Alkene
C. Alkyne
D. Alcohol

Reasoning:
A carbon-carbon double bond is characteristic of an alkene functional group.

Answer: B

Now solve the following chemistry problem.

Question:
{question}

Options:
{choices}

Think through the chemistry reasoning internally.

Output only the final answer letter.""",

    "p5_criteria_scaffold": """You are answering a chemistry visual question.

Before choosing, inspect the image for:
- molecular structure and bonding
- stereochemistry / chirality
- functional groups
- reaction arrows or products
- graphs, tables, labels, or equations
- numerical values and units

Use these visual cues to match the correct option.

Question:
{question}

Options:
{choices}

Output only the correct option letter.""",
}


client = OpenAI()


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()

    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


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

    out_csv = out_dir / f"gpt41_scienceqa_chemistry_{args.prompt_id}.csv"
    summary_csv = out_dir / f"gpt41_scienceqa_chemistry_{args.prompt_id}_summary.csv"

    print("Loading ScienceQA...")
    ds = load_dataset("derek-thomas/ScienceQA", split="test")

    chem = [
        x for x in ds
        if str(x["topic"]).lower() == "chemistry"
        and x.get("image", None) is not None
    ]

    print(f"ScienceQA Chemistry image questions: {len(chem)}")
    print(f"Running prompt: {args.prompt_id}")

    rows = []
    correct = 0
    total = 0

    benchmark_start = time.perf_counter()

    for idx, sample in enumerate(chem):
        question = sample["question"]
        choices = sample["choices"]

        gt = chr(65 + int(sample["answer"]))
        valid_letters = [chr(65+i) for i in range(len(choices))]

        prompt = make_prompt(args.prompt_id, question, choices)
        image_url = pil_to_data_url(sample["image"])

        start = time.perf_counter()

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
                max_output_tokens=16,
            )

            raw = response.output_text.strip()

            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "input_tokens", None) if usage else None
            output_tokens = getattr(usage, "output_tokens", None) if usage else None
            total_tokens = getattr(usage, "total_tokens", None) if usage else None

        except Exception as e:
            raw = f"ERROR: {e}"
            input_tokens = None
            output_tokens = None
            total_tokens = None

        latency = time.perf_counter() - start

        pred = parse_pred(raw, valid_letters)
        ok = pred == gt

        correct += int(ok)
        total += 1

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
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "choices": " | ".join(choices),
        })

    benchmark_time = time.perf_counter() - benchmark_start

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    preds = [r["prediction"] for r in rows]
    h, norm_h, unique_preds = entropy(preds)

    latencies = [r["latency_sec"] for r in rows]

    avg_input_tokens = sum([r["input_tokens"] or 0 for r in rows]) / len(rows)
    avg_output_tokens = sum([r["output_tokens"] or 0 for r in rows]) / len(rows)
    avg_total_tokens = sum([r["total_tokens"] or 0 for r in rows]) / len(rows)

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
            "avg_input_tokens",
            "avg_output_tokens",
            "avg_total_tokens",
        ])
        writer.writeheader()
        writer.writerow({
            "model": "GPT-4.1",
            "prompt_id": args.prompt_id,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": (correct / total * 100) if total else 0,
            "unique_predictions": unique_preds,
            "entropy": h,
            "normalized_entropy": norm_h,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": sum(latencies) / len(latencies),
            "avg_input_tokens": avg_input_tokens,
            "avg_output_tokens": avg_output_tokens,
            "avg_total_tokens": avg_total_tokens,
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_csv}")
    print(f"Prompt: {args.prompt_id}")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {correct / total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()