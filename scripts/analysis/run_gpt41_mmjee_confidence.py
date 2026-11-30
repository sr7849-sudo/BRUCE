import base64
import csv
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/gpt41_mmjee_confidence_raw.csv"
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


def make_prompt(question_type):
    if question_type == "MCQ-Single":
        return """Read the chemistry question and options from the image.

This is a single-correct MCQ.

Return ONLY in this exact format:
Answer: <A/B/C/D>
Confidence: <number from 0 to 1>

Confidence should reflect how likely your final answer is correct."""

    return """Read the chemistry question and options from the image.

This is a multiple-correct MCQ.

Return ONLY in this exact format:
Answer: <letters in alphabetical order, e.g. AC or BCD>
Confidence: <number from 0 to 1>

Confidence should reflect how likely your full selected set of letters is exactly correct."""


def parse_answer(raw, question_type):
    text = str(raw).strip().upper()

    m = re.search(r"ANSWER\s*:\s*([A-D]+)", text)
    if m:
        ans = m.group(1)
    else:
        letters = re.findall(r"[A-D]", text)
        ans = "".join(letters) if letters else "UNKNOWN"

    if question_type == "MCQ-Single":
        return ans[0] if ans and ans != "UNKNOWN" else "UNKNOWN"

    letters = re.findall(r"[A-D]", ans)
    return "".join(sorted(set(letters))) if letters else "UNKNOWN"


def parse_confidence(raw):
    text = str(raw).strip()

    m = re.search(r"Confidence\s*:\s*([01](?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        conf = float(m.group(1))
        return max(0.0, min(1.0, conf))

    nums = re.findall(r"\b(?:0(?:\.\d+)?|1(?:\.0+)?)\b", text)
    if nums:
        conf = float(nums[-1])
        return max(0.0, min(1.0, conf))

    return None


print("Loading MMJEE-Eval...")
ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

chem = [
    x for x in ds
    if x["subject"] == "Chemistry"
    and x["language"] == "English"
    and x["requires_image"] is True
    and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
]

print(f"MMJEE Chemistry MCQ questions: {len(chem)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "idx",
    "question_id",
    "question_type",
    "ground_truth",
    "prediction",
    "confidence",
    "raw_output",
    "correct",
]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for idx, sample in enumerate(chem):
        print(f"[{idx+1}/{len(chem)}] Running confidence eval...")

        image_url = pil_to_data_url(sample["image"])
        qtype = sample["question_type"]
        gt = normalize(sample["answer"])
        prompt = make_prompt(qtype)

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
                max_output_tokens=64,
            )

            raw = response.output_text.strip()

        except Exception as e:
            raw = f"ERROR: {e}"

        pred = parse_answer(raw, qtype)
        confidence = parse_confidence(raw)

        ok = pred == gt

        writer.writerow({
            "idx": idx,
            "question_id": sample["question_id"],
            "question_type": qtype,
            "ground_truth": gt,
            "prediction": pred,
            "confidence": confidence if confidence is not None else "",
            "raw_output": raw,
            "correct": ok,
        })
        f.flush()

        print(
            f"[{idx+1}] pred={pred} gt={gt} conf={confidence} correct={ok}"
        )

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print("=" * 80)