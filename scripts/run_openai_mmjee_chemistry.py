import base64
import csv
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/analysis/openai_gpt41_mmjee_chemistry_mcq.csv"
)

client = OpenAI()


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()

    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def normalize_answer(ans):
    return str(ans).strip().upper().replace(" ", "")


def parse_pred(text, question_type):
    text = str(text).strip().upper()

    if question_type in ["MCQ-Single", "MCQ-Multiple"]:
        letters = re.findall(r"[A-D]", text)
        if not letters:
            return "UNKNOWN"

        seen = []
        for x in letters:
            if x not in seen:
                seen.append(x)

        return "".join(sorted(seen))

    m = re.search(r"-?\d+(?:\.\d+)?", text)
    if m:
        return m.group(0)

    return text.replace(" ", "")


def is_correct(pred, gt, question_type):
    pred = normalize_answer(pred)
    gt = normalize_answer(gt)

    if question_type in ["MCQ-Single", "MCQ-Multiple"]:
        return pred == "".join(sorted(gt))

    try:
        return abs(float(pred) - float(gt)) < 1e-2
    except Exception:
        return pred == gt


def make_prompt(question_type):
    if question_type == "MCQ-Single":
        return """Read the chemistry question and answer options from the image.

This is a single-correct multiple-choice question.

Output only the correct option letter: A, B, C, or D."""

    if question_type == "MCQ-Multiple":
        return """Read the chemistry question and answer options from the image.

One or more options may be correct.

Return ONLY the correct option letters in alphabetical order.
Examples:
AC
BD
ABC

Do not include extra options.
Think carefully before selecting each option."""

print("Loading MMJEE-Eval...")
ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

chem = [
    x for x in ds
    if x["subject"] == "Chemistry"
    and x["language"] == "English"
    and x["requires_image"] is True
    and x["question_type"] in [
        "MCQ-Single",
        "MCQ-Multiple",
    ]
]

print(f"English chemistry image questions: {len(chem)}")

rows = []
correct = 0
total = 0
skipped = 0

for idx, sample in enumerate(chem):
    image = sample.get("image", None)

    if image is None:
        skipped += 1
        continue

    qtype = sample["question_type"]
    gt = normalize_answer(sample["answer"])

    prompt = make_prompt(qtype)
    image_url = pil_to_data_url(image)

    print(f"[{idx+1}/{len(chem)}] Running... type={qtype}")

    try:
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
            max_output_tokens=32,
        )

        raw = response.output_text.strip()

    except Exception as e:
        print(f"[{idx+1}] OpenAI error: {e}")
        raw = "ERROR"

    pred = parse_pred(raw, qtype)
    ok = is_correct(pred, gt, qtype)

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}] pred={pred} gt={gt} raw={repr(raw)} correct={ok}"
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