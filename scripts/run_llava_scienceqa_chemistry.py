import csv
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    LlavaNextProcessor,
    LlavaNextForConditionalGeneration,
)

MODEL_NAME = "llava-hf/llava-v1.6-mistral-7b-hf"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/scienceqa/llava_scienceqa_chemistry.csv"
)

print("Loading ScienceQA...")
ds = load_dataset("derek-thomas/ScienceQA", split="test")

chem = [
    x for x in ds
    if str(x["topic"]).lower() == "chemistry"
]

print(f"Chemistry questions: {len(chem)}")

print("Loading processor...")
processor = LlavaNextProcessor.from_pretrained(MODEL_NAME)

print("Loading model...")
model = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
).eval().cuda()


def make_prompt(question, choices):

    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )

    return f"""
Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{opts}

Output only the correct option letter.
"""


def parse_pred(text, valid_letters):

    text = text.strip().upper()

    if text in valid_letters:
        return text

    m = re.search(r"\b([A-Z])\b", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    for ch in text:
        if ch in valid_letters:
            return ch

    return "UNKNOWN"


rows = []

correct = 0
total = 0

for idx, sample in enumerate(chem):

    image = sample.get("image", None)

    if image is None:
        continue

    try:
        image = image.convert("RGB")
    except Exception:
        continue

    question = sample["question"]
    choices = sample["choices"]

    gt = chr(65 + int(sample["answer"]))

    valid_letters = [chr(65+i) for i in range(len(choices))]

    prompt_text = make_prompt(question, choices)

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    prompt = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
    )

    try:

        inputs = processor(
            text=prompt,
            images=image,
            return_tensors="pt",
        )

    except Exception as e:
        print(f"[{idx+1}] processor failed: {e}")
        continue

    inputs = {
        k: (
            v.to("cuda", torch.float16)
            if v.dtype == torch.float
            else v.to("cuda")
        )
        for k, v in inputs.items()
    }

    try:

        with torch.no_grad():

            output = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
            )

        raw = processor.decode(
            output[0],
            skip_special_tokens=True,
        )

    except Exception as e:
        print(f"[{idx+1}] generation failed: {e}")
        continue

    pred = parse_pred(raw, valid_letters)

    ok = pred == gt

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}] pred={pred} gt={gt} correct={ok}"
    )

    rows.append({
        "question": question,
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": ok,
    })

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

if len(rows) > 0:

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

acc = correct / total if total else 0.0

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {acc:.4f}")
print("=" * 80)