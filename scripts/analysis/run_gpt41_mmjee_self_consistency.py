import base64
import csv
import re
import tempfile
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"
N_RUNS = 5

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/gpt41_mmjee_self_consistency_raw.csv"
)

client = OpenAI()


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def normalize(ans):
    return str(ans).strip().upper().replace(" ", "")


def parse_pred(text, question_type):
    text = str(text).strip().upper()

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


def make_prompt(question_type):
    if question_type == "MCQ-Single":
        return """Read the chemistry question and options from the image.

Think carefully internally.

This is a single-correct MCQ.

Return ONLY one option letter: A, B, C, or D."""

    return """Read the chemistry question and options from the image.

Think carefully internally.

This is a multiple-correct MCQ.

Return ONLY the correct option letters in alphabetical order.
Examples:
AC
BD
ABC

Do not include explanation."""


print("Loading MMJEE...")
ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

chem = [
    x for x in ds
    if x["subject"] == "Chemistry"
    and x["language"] == "English"
    and x["requires_image"] is True
    and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
]

print(f"MCQ Chemistry questions: {len(chem)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "idx",
    "question_id",
    "question_type",
    "run_id",
    "ground_truth",
    "prediction",
    "raw_output",
    "correct",
]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for idx, sample in enumerate(chem):
        image_url = pil_to_data_url(sample["image"])
        qtype = sample["question_type"]
        gt = normalize(sample["answer"])
        prompt = make_prompt(qtype)

        for run_id in range(N_RUNS):
            print(f"[{idx+1}/{len(chem)}] run {run_id+1}/{N_RUNS}")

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
                    temperature=0.7,
                    max_output_tokens=32,
                )

                raw = response.output_text.strip()

            except Exception as e:
                raw = f"ERROR: {e}"

            pred = parse_pred(raw, qtype)
            ok = pred == gt

            writer.writerow({
                "idx": idx,
                "question_id": sample["question_id"],
                "question_type": qtype,
                "run_id": run_id,
                "ground_truth": gt,
                "prediction": pred,
                "raw_output": raw,
                "correct": ok,
            })
            f.flush()

print(f"Saved: {OUT_CSV}")