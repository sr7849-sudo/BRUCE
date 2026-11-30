import ast
import csv
import re
import argparse
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

PROMPTS = {
    "p1_direct": """Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{choices}

Output only the correct option letter.
Answer:""",

    "p2_zero_shot_cot": """Solve the chemistry problem step-by-step internally using the image.

Question:
{question}

Options:
{choices}

Think carefully step-by-step before selecting the final answer.

Output only the final answer letter.
Answer:""",

    "p3_expert_persona": """You are a PhD-level chemistry expert specializing in scientific visual reasoning.

Analyze the image and chemistry concepts carefully.

Question:
{question}

Options:
{choices}

Output only the correct answer letter.
Answer:""",

    "p4_rationale_fewshot": """Example:

Question:
A hydrocarbon contains a carbon-carbon double bond. Which functional group classification best matches this molecule?

Options:
A. Alkane
B. Alkene
C. Alkyne
D. Alcohol

Reasoning:
A carbon-carbon double bond is characteristic of an alkene functional group.

Answer: B

Now solve the following chemistry problem.

Question:
{question}

Options:
{choices}

Think through the chemistry reasoning internally.

Output only the final answer letter.
Answer:""",

    "p5_criteria_scaffold": """You are answering a chemistry visual question.

Before choosing, inspect the image for:
- molecular structure and bonding
- stereochemistry / chirality
- functional groups
- reaction arrows or products
- graphs, tables, labels, or equations
- numerical values and units

Use these visual cues to match the correct option.

Question:
{question}

Options:
{choices}

Output only the correct option letter.
Answer:""",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size=448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def dynamic_preprocess(image, image_size=448):
    return [image.resize((image_size, image_size))]

def load_image_from_pil(image, input_size=448):
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size)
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

parser = argparse.ArgumentParser()
parser.add_argument("--prompt_id", type=str, required=True)
args = parser.parse_args()

PROMPT_ID = args.prompt_id
PROMPT_TEMPLATE = PROMPTS[PROMPT_ID]

OUT_CSV = Path(
    f"/scratch/sr7849/vlm_chem_eval/outputs/prompt_ablation/internvl25_8b_{PROMPT_ID}.csv"
)

print(f"Running prompt ablation with: {PROMPT_ID}")

print("Loading dataset...")
dataset = load_dataset("MMMU/MMMU", "Chemistry")
data = dataset["validation"]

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
mcq_total = 0
mcq_correct = 0

for idx, sample in enumerate(data):
    image, image_key = get_first_image(sample)

    if image is None:
        continue

    qtype = sample.get("question_type", "")
    if qtype != "multiple-choice":
        continue

    question = clean_question(sample["question"])
    options = parse_options(sample["options"])
    gt = sample["answer"]

    valid_letters = [chr(65+i) for i in range(len(options))]

    choices = "\n".join([
        f"{chr(65+i)}. {opt}"
        for i, opt in enumerate(options)
    ])

    prompt = PROMPT_TEMPLATE.format(
        question=question,
        choices=choices,
    )

    pixel_values = load_image_from_pil(image, input_size=448)
    pixel_values = pixel_values.to(torch.bfloat16).cuda()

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
        f"[{idx+1}/{len(data)}] "
        f"id={sample['id']} pred={pred} gt={gt} "
        f"raw={repr(raw)} correct={correct}"
    )

    rows.append({
        "idx": idx,
        "id": sample["id"],
        "prompt_id": PROMPT_ID,
        "question_type": qtype,
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": correct,
    })

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

acc = mcq_correct / mcq_total if mcq_total else 0

print("=" * 80)
print(f"Prompt: {PROMPT_ID}")
print(f"Saved: {OUT_CSV}")
print(f"MCQ correct: {mcq_correct}/{mcq_total}")
print(f"Accuracy: {acc:.4f}")
print("=" * 80)