import ast
import csv
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

MODEL_NAME = "Qwen/Qwen2-VL-7B-Instruct"
OUT_CSV = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/qwen2vl7b_mmmuchem_validation.csv")

def clean_question(q):
    for i in range(1, 8):
        q = q.replace(f"<image {i}>", "")
    return " ".join(q.split())

def parse_options(options):
    if isinstance(options, str):
        return ast.literal_eval(options)
    return options

def get_first_image(sample):
    for i in range(1, 8):
        key = f"image_{i}"
        if sample.get(key) is not None:
            return sample[key].convert("RGB"), key
    return None, None

def make_prompt(question, options):
    choices = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])
    return f"""Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{choices}

Output only the correct option letter."""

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

print("Loading dataset...")
dataset = load_dataset("MMMU/MMMU", "Chemistry")
data = dataset["validation"]

print("Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_NAME)

print("Loading model...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
).eval()

rows = []
mcq_total = 0
mcq_correct = 0
open_total = 0

print(f"Running Qwen2-VL on {len(data)} Chemistry validation samples...")

for idx, sample in enumerate(data):
    image, image_key = get_first_image(sample)
    if image is None:
        continue

    qtype = sample.get("question_type", "")
    question = clean_question(sample["question"])
    gt = sample["answer"]

    if qtype != "multiple-choice":
        open_total += 1
        continue

    options = parse_options(sample["options"])
    valid_letters = [chr(65+i) for i in range(len(options))]
    prompt = make_prompt(question, options)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    raw = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    pred = parse_pred(raw, valid_letters)
    correct = pred == gt

    mcq_total += 1
    mcq_correct += int(correct)

    print(f"[{idx+1}/{len(data)}] id={sample['id']} pred={pred} gt={gt} raw={repr(raw)} correct={correct}")

    rows.append({
        "idx": idx,
        "id": sample["id"],
        "model": "Qwen2-VL-7B-Instruct",
        "question_type": qtype,
        "image_key": image_key,
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": correct,
        "subfield": sample.get("subfield", ""),
        "topic_difficulty": sample.get("topic_difficulty", ""),
        "question": question,
        "options": " | ".join(options),
    })

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

acc = mcq_correct / mcq_total if mcq_total else 0.0

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"MCQ total: {mcq_total}")
print(f"MCQ correct: {mcq_correct}")
print(f"MCQ accuracy: {acc:.4f}")
print(f"Open-ended skipped: {open_total}")
print("=" * 80)