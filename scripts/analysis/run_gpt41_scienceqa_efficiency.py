import base64
import csv
import re
import tempfile
import time
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/gpt41_scienceqa_efficiency.csv"
)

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


def make_prompt(question, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    return f"""Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{opts}

Output only the correct option letter."""


print("Loading ScienceQA...")
ds = load_dataset("derek-thomas/ScienceQA", split="test")

chem = [
    x for x in ds
    if str(x["topic"]).lower() == "chemistry"
    and x.get("image", None) is not None
]

print(f"ScienceQA Chemistry image questions: {len(chem)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

rows = []
correct = 0
total = 0
start_all = time.perf_counter()

for idx, sample in enumerate(chem):
    question = sample["question"]
    choices = sample["choices"]
    gt = chr(65 + int(sample["answer"]))
    valid_letters = [chr(65+i) for i in range(len(choices))]

    prompt = make_prompt(question, choices)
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
        input_tokens = output_tokens = total_tokens = None

    elapsed = time.perf_counter() - start
    pred = parse_pred(raw, valid_letters)
    ok = pred == gt

    correct += int(ok)
    total += 1

    rows.append({
        "idx": idx,
        "model": "GPT-4.1",
        "ground_truth": gt,
        "prediction": pred,
        "correct": ok,
        "raw_output": raw,
        "latency_sec": elapsed,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    })

    print(f"[{idx+1}/{len(chem)}] latency={elapsed:.3f}s pred={pred} gt={gt} correct={ok}")

benchmark_time = time.perf_counter() - start_all

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

summary_path = OUT_CSV.with_name("gpt41_scienceqa_efficiency_summary.csv")

latencies = [r["latency_sec"] for r in rows]

with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "model",
        "num_questions",
        "correct",
        "accuracy",
        "benchmark_time_sec",
        "avg_latency_sec",
        "peak_vram_allocated_gb",
        "peak_vram_reserved_gb",
        "avg_input_tokens",
        "avg_output_tokens",
        "avg_total_tokens",
    ])
    writer.writeheader()
    writer.writerow({
        "model": "GPT-4.1",
        "num_questions": total,
        "correct": correct,
        "accuracy": correct / total if total else 0,
        "benchmark_time_sec": benchmark_time,
        "avg_latency_sec": sum(latencies) / len(latencies),
        "peak_vram_allocated_gb": "API",
        "peak_vram_reserved_gb": "API",
        "avg_input_tokens": sum([r["input_tokens"] or 0 for r in rows]) / len(rows),
        "avg_output_tokens": sum([r["output_tokens"] or 0 for r in rows]) / len(rows),
        "avg_total_tokens": sum([r["total_tokens"] or 0 for r in rows]) / len(rows),
    })

print(f"Saved: {OUT_CSV}")
print(f"Saved summary: {summary_path}")