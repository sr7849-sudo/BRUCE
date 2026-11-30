import ast
import csv
import re
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"
OUT_CSV = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/internvl25_8b_mmmuchem_validation.csv")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def dynamic_preprocess(image, image_size=448, use_thumbnail=True):
    # Conservative one-tile mode for memory stability on A100.
    # This is less high-res than official dynamic tiling but reliable.
    images = [image.resize((image_size, image_size))]
    if use_thumbnail and len(images) != 1:
        images.append(image.resize((image_size, image_size)))
    return images


def load_image_from_pil(image, input_size=448):
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True)
    pixel_values = [transform(img) for img in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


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
    return f"""<image>
Answer the chemistry multiple-choice question using the image.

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

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    use_fast=False,
)

print("Loading InternVL model...")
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
mcq_total = 0
mcq_correct = 0
open_total = 0

print(f"Running InternVL2.5-8B on {len(data)} Chemistry validation samples...")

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

    pixel_values = load_image_from_pil(image, input_size=448).to(torch.bfloat16).cuda()

    with torch.no_grad():
        raw = model.chat(
            tokenizer,
            pixel_values,
            prompt,
            generation_config,
        ).strip()

    pred = parse_pred(raw, valid_letters)
    correct = pred == gt

    mcq_total += 1
    mcq_correct += int(correct)

    print(
        f"[{idx+1}/{len(data)}] id={sample['id']} "
        f"pred={pred} gt={gt} raw={repr(raw)} correct={correct}"
    )

    rows.append({
        "idx": idx,
        "id": sample["id"],
        "model": "InternVL2.5-8B",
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