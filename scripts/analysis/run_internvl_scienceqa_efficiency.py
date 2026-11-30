import csv
import re
import time
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/internvl_scienceqa_efficiency.csv"
)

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


def make_prompt(question, choices):
    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )

    return f"""<image>
Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{opts}

Output only the correct option letter.

Answer:"""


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

generation_config = dict(
    max_new_tokens=8,
    do_sample=False,
)

torch.cuda.reset_peak_memory_stats()

rows = []
correct = 0
total = 0

benchmark_start = time.perf_counter()

for idx, sample in enumerate(chem):
    question = sample["question"]
    choices = sample["choices"]

    gt = chr(65 + int(sample["answer"]))
    valid_letters = [chr(65+i) for i in range(len(choices))]

    prompt = make_prompt(question, choices)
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
    elapsed = time.perf_counter() - start

    pred = parse_pred(raw, valid_letters)
    ok = pred == gt

    correct += int(ok)
    total += 1

    output_tokens_est = len(tokenizer.encode(raw, add_special_tokens=False))

    rows.append({
        "idx": idx,
        "model": "InternVL2.5-8B",
        "question": question,
        "ground_truth": gt,
        "prediction": pred,
        "correct": ok,
        "raw_output": raw,
        "latency_sec": elapsed,
        "output_tokens_est": output_tokens_est,
        "tokens_per_sec_est": output_tokens_est / elapsed if elapsed > 0 else 0,
    })

    print(
        f"[{idx+1}/{len(chem)}] "
        f"latency={elapsed:.3f}s pred={pred} gt={gt} correct={ok}"
    )

benchmark_time = time.perf_counter() - benchmark_start

peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

summary_path = OUT_CSV.with_name("internvl_scienceqa_efficiency_summary.csv")

with open(summary_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "model",
        "num_questions",
        "correct",
        "accuracy",
        "model_load_time_sec",
        "benchmark_time_sec",
        "avg_latency_sec",
        "peak_vram_allocated_gb",
        "peak_vram_reserved_gb",
        "avg_tokens_per_sec_est",
    ])
    writer.writeheader()
    writer.writerow({
        "model": "InternVL2.5-8B",
        "num_questions": total,
        "correct": correct,
        "accuracy": correct / total if total else 0,
        "model_load_time_sec": model_load_time,
        "benchmark_time_sec": benchmark_time,
        "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
        "peak_vram_allocated_gb": peak_vram_gb,
        "peak_vram_reserved_gb": peak_reserved_gb,
        "avg_tokens_per_sec_est": sum(r["tokens_per_sec_est"] for r in rows) / len(rows),
    })

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"Saved summary: {summary_path}")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {correct / total if total else 0:.4f}")
print(f"Avg latency: {sum(r['latency_sec'] for r in rows)/len(rows):.3f}s")
print(f"Peak VRAM allocated: {peak_vram_gb:.2f} GB")
print(f"Peak VRAM reserved: {peak_reserved_gb:.2f} GB")
print("=" * 80)
