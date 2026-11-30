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
    "/scratch/sr7849/vlm_chem_eval/outputs/mathvista/gpt41_mathvista_mcq.csv"
)

client = OpenAI()


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def parse_choices(choices):
    if choices is None:
        return []
    if isinstance(choices, list):
        return choices
    return []


def parse_pred(raw, valid_letters):
    text = str(raw).strip().upper()

    if text in valid_letters:
        return text

    m = re.search(r"\b([A-Z])\b", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    for ch in text:
        if ch in valid_letters:
            return ch

    return "UNKNOWN"


def normalize_gt(answer):
    return str(answer).strip().upper()


def make_prompt(query, choices):
    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )

    return f"""Answer the MathVista multiple-choice visual reasoning question using the image.

Question:
{query}

Options:
{opts}

Output only the correct option letter."""


print("Loading MathVista...")
ds = load_dataset("AI4Math/MathVista", split="testmini")

data = [
    x for x in ds
    if x["question_type"] == "multi_choice"
    and x.get("decoded_image", None) is not None
    and x.get("choices", None) is not None
]

print(f"MathVista MCQ samples: {len(data)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

rows = []
correct = 0
total = 0
start_all = time.perf_counter()

def get_gt_letter(answer, choices):
    ans = str(answer).strip()

    # If answer is already A/B/C/D
    if ans.upper() in [chr(65+i) for i in range(len(choices))]:
        return ans.upper()

    # If answer is numeric index
    if ans.isdigit():
        idx = int(ans)
        if 0 <= idx < len(choices):
            return chr(65 + idx)

    # If answer is exact option text
    for i, choice in enumerate(choices):
        if str(choice).strip().lower() == ans.lower():
            return chr(65 + i)

    # Fuzzy fallback
    for i, choice in enumerate(choices):
        if ans.lower() in str(choice).strip().lower():
            return chr(65 + i)

    return ans.upper()

for idx, sample in enumerate(data):
    query = sample["query"]
    choices = parse_choices(sample["choices"])

    gt = get_gt_letter(sample["answer"], choices)
    
    valid_letters = [chr(65+i) for i in range(len(choices))]

    prompt = make_prompt(query, choices)
    image_url = pil_to_data_url(sample["decoded_image"])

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

    latency = time.perf_counter() - start

    pred = parse_pred(raw, valid_letters)
    ok = pred == gt

    correct += int(ok)
    total += 1

    rows.append({
        "idx": idx,
        "model": MODEL_NAME,
        "question_type": sample["question_type"],
        "answer_type": sample["answer_type"],
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": ok,
        "latency_sec": latency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "query": query,
        "choices": " | ".join(map(str, choices)),
        "metadata": str(sample.get("metadata", "")),
    })

    print(f"[{idx+1}/{len(data)}] pred={pred} gt={gt} correct={ok} latency={latency:.3f}s")

benchmark_time = time.perf_counter() - start_all

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

summary_path = OUT_CSV.with_name("gpt41_mathvista_mcq_summary.csv")

with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "model", "num_questions", "correct", "accuracy",
        "benchmark_time_sec", "avg_latency_sec",
        "peak_vram_allocated_gb", "peak_vram_reserved_gb",
        "avg_input_tokens", "avg_output_tokens", "avg_total_tokens",
    ])
    writer.writeheader()
    writer.writerow({
        "model": "GPT-4.1",
        "num_questions": total,
        "correct": correct,
        "accuracy": correct / total if total else 0,
        "benchmark_time_sec": benchmark_time,
        "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
        "peak_vram_allocated_gb": "API",
        "peak_vram_reserved_gb": "API",
        "avg_input_tokens": sum([r["input_tokens"] or 0 for r in rows]) / len(rows),
        "avg_output_tokens": sum([r["output_tokens"] or 0 for r in rows]) / len(rows),
        "avg_total_tokens": sum([r["total_tokens"] or 0 for r in rows]) / len(rows),
    })

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"Saved summary: {summary_path}")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {correct / total if total else 0:.4f}")
print("=" * 80)