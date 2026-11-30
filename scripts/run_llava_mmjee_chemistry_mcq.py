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
    "/scratch/sr7849/vlm_chem_eval/outputs/analysis/llava_mmjee_chemistry_mcq.csv"
)

print("Loading MMJEE-Eval...")
ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

chem = [
    x for x in ds
    if x["subject"] == "Chemistry"
    and x["language"] == "English"
    and x["requires_image"] is True
    and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
]

print(f"MCQ Chemistry questions: {len(chem)}")


print("Loading processor...")
processor = LlavaNextProcessor.from_pretrained(MODEL_NAME)

print("Loading model...")
model = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
).eval().cuda()


def normalize_answer(ans):
    return str(ans).strip().upper().replace(" ", "")


def make_prompt(question_type):
    if question_type == "MCQ-Single":
        return """
Read the chemistry question and answer options from the image.

This is a single-correct multiple-choice question.

Output only the correct option letter: A, B, C, or D.
"""

    return """
Read the chemistry question and answer options from the image.

This is a multiple-correct multiple-choice question.

One or more options may be correct.

Return ONLY the correct option letters in alphabetical order.
Examples:
AC
BD
ABC

Do not include explanation.
Do not include extra options.
"""


def parse_pred(text, question_type):
    text = str(text).strip().upper()

    # LLaVA often repeats the prompt, so try to isolate after "ASSISTANT:"
    if "ASSISTANT:" in text:
        text = text.split("ASSISTANT:")[-1].strip()

    letters = re.findall(r"[A-D]", text)

    if not letters:
        return "UNKNOWN"

    if question_type == "MCQ-Single":
        return letters[0]

    seen = []
    for x in letters:
        if x not in seen:
            seen.append(x)

    return "".join(sorted(seen))


rows = []
correct = 0
total = 0
skipped = 0

for idx, sample in enumerate(chem):
    image = sample.get("image", None)

    if image is None:
        skipped += 1
        continue

    try:
        image = image.convert("RGB")
    except Exception:
        skipped += 1
        continue

    qtype = sample["question_type"]
    gt = normalize_answer(sample["answer"])

    prompt_text = make_prompt(qtype)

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
        skipped += 1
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
                max_new_tokens=32,
                do_sample=False,
            )

        raw = processor.decode(
            output[0],
            skip_special_tokens=True,
        )

    except Exception as e:
        print(f"[{idx+1}] generation failed: {e}")
        skipped += 1
        continue

    pred = parse_pred(raw, qtype)
    ok = pred == gt

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}/{len(chem)}] "
        f"type={qtype} pred={pred} gt={gt} correct={ok}"
    )

    rows.append({
        "idx": idx,
        "model": MODEL_NAME,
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

if rows:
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
print(f"Skipped: {skipped}")
print("=" * 80)