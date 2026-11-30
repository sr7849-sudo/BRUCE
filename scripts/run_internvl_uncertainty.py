import csv
import math
import re
from collections import Counter
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/analysis/internvl_uncertainty.csv"
)

NUM_RUNS = 5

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


def entropy_from_counts(counter):

    total = sum(counter.values())

    ent = 0.0

    for v in counter.values():

        p = v / total
        ent -= p * math.log2(p)

    return ent


print("Loading MMMU Chemistry...")

ds = load_dataset("MMMU/MMMU", "Chemistry", split="validation")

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

rows = []

for idx, sample in enumerate(ds):

    if sample["question_type"] != "multiple-choice":
        continue

    image = None

    for k, v in sample.items():
        if "image" in k and v is not None:
            image = v
            break

    if image is None:
        continue

    try:
        image = image.convert("RGB")
    except Exception:
        continue

    question = sample["question"]
    choices = sample["options"]
    gt = sample["answer"]

    valid_letters = [chr(65+i) for i in range(len(choices))]

    opts = "\n".join([
        f"{chr(65+i)}. {c}"
        for i, c in enumerate(choices)
    ])

    prompt = f"""<image>
Answer the chemistry multiple-choice question.

Question:
{question}

Options:
{opts}

Output only the correct option letter.
"""

    pixel_values = load_image(image).to(torch.bfloat16).cuda()

    predictions = []

    for _ in range(NUM_RUNS):

        with torch.no_grad():

            raw = model.chat(
                tokenizer,
                pixel_values,
                prompt,
                dict(
                    max_new_tokens=8,
                    do_sample=True,
                    temperature=0.7,
                )
            ).strip()

        pred = parse_pred(raw, valid_letters)

        predictions.append(pred)

    counter = Counter(predictions)

    majority_pred = counter.most_common(1)[0][0]
    agreement = counter.most_common(1)[0][1] / NUM_RUNS

    ent = entropy_from_counts(counter)

    correct = majority_pred == gt

    rows.append({
        "id": sample["id"],
        "ground_truth": gt,
        "predictions": str(predictions),
        "majority_prediction": majority_pred,
        "agreement_rate": agreement,
        "entropy": ent,
        "correct": correct,
    })

    print(
        f"[{idx+1}] "
        f"agreement={agreement:.2f} "
        f"entropy={ent:.2f} "
        f"correct={correct}"
    )

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print("=" * 80)