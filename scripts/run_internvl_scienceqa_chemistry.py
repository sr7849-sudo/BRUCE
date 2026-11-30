import csv
import re
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/scienceqa/internvl_scienceqa_chemistry.csv"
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
]

print(f"Chemistry questions: {len(chem)}")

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
    max_new_tokens=8,
    do_sample=False,
)

rows = []

correct = 0
total = 0

for idx, sample in enumerate(chem):

    if sample["image"] is None:
        continue

    question = sample["question"]
    choices = sample["choices"]

    gt = chr(65 + int(sample["answer"]))

    valid_letters = [chr(65+i) for i in range(len(choices))]

    prompt = make_prompt(question, choices)

    pixel_values = load_image(sample["image"]).to(torch.bfloat16).cuda()

    with torch.no_grad():
        raw = model.chat(
            tokenizer,
            pixel_values,
            prompt,
            generation_config,
        ).strip()

    pred = parse_pred(raw, valid_letters)

    ok = pred == gt

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}] pred={pred} gt={gt} "
        f"correct={ok}"
    )

    rows.append({
        "question": question,
        "ground_truth": gt,
        "prediction": pred,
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