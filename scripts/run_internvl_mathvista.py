import csv
import re
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"
OUT_CSV = Path("/scratch/sr7849/vlm_chem_eval/outputs/mathvista/internvl_mathvista_testmini_multichoice.csv")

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


def parse_choices(sample):
    choices = sample.get("choices", None)
    if choices is None:
        choices = sample.get("options", None)
    return choices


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


def make_prompt(question, choices):
    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )

    return f"""<image>
Answer the visual reasoning multiple-choice question using the image.

Question:
{question}

Options:
{opts}

Output only the correct option letter.

Answer:"""


print("Loading MathVista...")
ds = load_dataset("AI4Math/MathVista", split="testmini")

# Use only multi-choice examples with images and choices.
examples = []
for x in ds:
    if x.get("question_type") != "multi_choice":
        continue

    if x.get("choices") is None:
        continue

    if x.get("decoded_image") is None:
        continue

    examples.append(x)

print(f"MathVista testmini multi-choice image examples: {len(examples)}")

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
    max_new_tokens=16,
    do_sample=False,
)

rows = []
correct = 0
total = 0

for idx, sample in enumerate(examples):
    image = sample["decoded_image"]

    try:
        image = image.convert("RGB")
    except Exception:
        continue

    question = sample["query"]
    choices = sample["choices"]

    # MathVista answer for multi-choice is often the answer text, not the letter.
    answer = str(sample["answer"]).strip()

    valid_letters = [chr(65+i) for i in range(len(choices))]
    prompt = make_prompt(question, choices)

    pixel_values = load_image(image).to(torch.bfloat16).cuda()

    with torch.no_grad():
        raw = model.chat(
            tokenizer,
            pixel_values,
            prompt,
            generation_config,
        ).strip()

    pred_letter = parse_pred(raw, valid_letters)
    pred_answer = choices[ord(pred_letter) - 65] if pred_letter in valid_letters else "UNKNOWN"

    # Mark correct if letter maps to the answer text or if raw/pred matches answer string.
    ok = (
        str(pred_answer).strip().lower() == answer.lower()
        or pred_letter == answer.upper()
        or raw.strip().lower() == answer.lower()
    )

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}/{len(examples)}] pred={pred_letter} pred_ans={pred_answer!r} "
        f"gt={answer!r} correct={ok}"
    )

    rows.append({
        "pid": sample.get("pid", ""),
        "question_type": sample.get("question_type", ""),
        "answer_type": sample.get("answer_type", ""),
        "task": sample.get("metadata", {}).get("task", ""),
        "context": sample.get("metadata", {}).get("context", ""),
        "grade": sample.get("metadata", {}).get("grade", ""),
        "skills": str(sample.get("metadata", {}).get("skills", "")),
        "question": question,
        "choices": " | ".join(map(str, choices)),
        "ground_truth": answer,
        "prediction_letter": pred_letter,
        "prediction_answer": pred_answer,
        "raw_output": raw,
        "correct": ok,
    })

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

acc = correct / total if total else 0.0

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {acc:.4f}")
print("=" * 80)