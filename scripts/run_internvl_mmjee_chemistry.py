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
    "/scratch/sr7849/vlm_chem_eval/outputs/analysis/internvl_mmjee_chemistry_mcq.csv"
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


def make_prompt(question_type):
    if question_type == "MCQ-Single":
        return """<image>
Read the chemistry question and answer options from the image.

This is a single-correct multiple-choice question.

Output only the correct option letter: A, B, C, or D.

Answer:"""

    elif question_type == "MCQ-Multiple":
        return """<image>
Read the chemistry question and answer options from the image.

This is a multiple-correct multiple-choice question.

Output only the correct option letters together, such as AC, BD, or ABC.
Do not add explanation.

Answer:"""

    else:
        return """<image>
Read the chemistry question from the image.

Solve the problem and output only the final answer.
Do not add explanation.

Answer:"""


def normalize_answer(ans):
    return str(ans).strip().upper().replace(" ", "")


def parse_prediction(raw, question_type):
    text = str(raw).strip().upper()

    if question_type in ["MCQ-Single", "MCQ-Multiple"]:
        letters = re.findall(r"[A-D]", text)
        if not letters:
            return "UNKNOWN"

        # remove duplicates but preserve order
        seen = []
        for x in letters:
            if x not in seen:
                seen.append(x)

        return "".join(sorted(seen))

    # Numeric / integer style answers
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    if m:
        return m.group(0)

    return text.replace(" ", "")


def is_correct(pred, gt, question_type):
    pred = normalize_answer(pred)
    gt = normalize_answer(gt)

    if question_type in ["MCQ-Single", "MCQ-Multiple"]:
        return pred == "".join(sorted(gt))

    # numeric tolerance for integer/float answers
    try:
        return abs(float(pred) - float(gt)) < 1e-2
    except Exception:
        return pred == gt


print("Loading MMJEE-Eval...")
ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

chem = [
    x for x in ds
    if x["subject"] == "Chemistry"
    and x["language"] == "English"
    and x["requires_image"] is True
    and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
]

print(f"English chemistry image questions: {len(chem)}")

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

for idx, sample in enumerate(chem):
    qtype = sample["question_type"]
    gt = normalize_answer(sample["answer"])

    prompt = make_prompt(qtype)

    pixel_values = load_image(sample["image"]).to(torch.bfloat16).cuda()

    with torch.no_grad():
        raw = model.chat(
            tokenizer,
            pixel_values,
            prompt,
            generation_config,
        ).strip()

    pred = parse_prediction(raw, qtype)
    ok = is_correct(pred, gt, qtype)

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}/{len(chem)}] "
        f"type={qtype} pred={pred} gt={gt} correct={ok}"
    )

    rows.append({
        "question_id": sample["question_id"],
        "subject": sample["subject"],
        "question_type": qtype,
        "year": sample["year"],
        "paper": sample["paper"],
        "language": sample["language"],
        "requires_image": sample["requires_image"],
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": ok,
        "answer_sources": sample["answer_sources"],
    })

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

acc = correct / total if total else 0.0

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"MCQ Chemistry questions: {len(chem)}")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {acc:.4f}")
print("=" * 80)