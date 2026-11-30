import ast
import base64
import csv
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"
OUT_CSV = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/openai_gpt41_chemistry_full.csv")

# 10 representative MCQs:
# includes all-failed, InternVL-only success, LLaVA-only success
TARGET_IDS = None
client = OpenAI()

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

def pil_to_data_url(image):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"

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

rows = []
correct_count = 0
total_count = 0

for sample in data:

    if TARGET_IDS is not None and sample["id"] not in TARGET_IDS:
        continue

    image, image_key = get_first_image(sample)

    question = clean_question(sample["question"])
    options = parse_options(sample["options"])
    gt = sample["answer"]
    valid_letters = [chr(65+i) for i in range(len(options))]
    prompt = make_prompt(question, options)
    image_url = pil_to_data_url(image)

    print(f"Running {sample['id']}...")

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
    pred = parse_pred(raw, valid_letters)
    correct = pred == gt

    total_count += 1
    correct_count += int(correct)

    print(f"id={sample['id']} pred={pred} gt={gt} raw={repr(raw)} correct={correct}")

    rows.append({
        "id": sample["id"],
        "model": MODEL_NAME,
        "question_type": sample.get("question_type", ""),
        "image_key": image_key,
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": correct,
        "question": question,
        "options": " | ".join(options),
    })

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

acc = correct_count / total_count if total_count else 0.0

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"Correct: {correct_count}/{total_count}")
print(f"Accuracy: {acc:.4f}")
print("=" * 80)