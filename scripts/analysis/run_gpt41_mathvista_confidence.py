import base64
import csv
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/gpt41_mathvista_confidence_raw.csv"
)

client = OpenAI()


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def get_gt_letter(answer, choices):
    ans = str(answer).strip()
    valid_letters = [chr(65+i) for i in range(len(choices))]

    if ans.upper() in valid_letters:
        return ans.upper()

    if ans.isdigit():
        idx = int(ans)
        if 0 <= idx < len(choices):
            return chr(65 + idx)

    for i, choice in enumerate(choices):
        if str(choice).strip().lower() == ans.lower():
            return chr(65 + i)

    for i, choice in enumerate(choices):
        if ans.lower() in str(choice).strip().lower():
            return chr(65 + i)

    return ans.upper()


def make_prompt(query, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    return f"""Answer the MathVista multiple-choice visual reasoning question using the image.

Question:
{query}

Options:
{opts}

Return ONLY in this exact format:
Answer: <option letter>
Confidence: <number from 0 to 1>

Confidence should reflect how likely your final answer is correct."""


def parse_answer(raw, valid_letters):
    text = str(raw).strip().upper()

    m = re.search(r"ANSWER\s*:\s*([A-Z])", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    m = re.search(r"\b([A-Z])\b", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    for ch in text:
        if ch in valid_letters:
            return ch

    return "UNKNOWN"


def parse_confidence(raw):
    text = str(raw).strip()

    m = re.search(r"Confidence\s*:\s*([01](?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return max(0.0, min(1.0, float(m.group(1))))

    nums = re.findall(r"\b(?:0(?:\.\d+)?|1(?:\.0+)?)\b", text)
    if nums:
        return max(0.0, min(1.0, float(nums[-1])))

    return None


print("Loading MathVista...")
ds = load_dataset("AI4Math/MathVista", split="testmini")

data = [
    x for x in ds
    if x["question_type"] == "multi_choice"
    and x.get("decoded_image", None) is not None
    and x.get("choices", None) is not None
]

print(f"MathVista MCQ samples: {len(data)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "idx",
    "ground_truth",
    "prediction",
    "confidence",
    "raw_output",
    "correct",
]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for idx, sample in enumerate(data):
        choices = sample["choices"]
        gt = get_gt_letter(sample["answer"], choices)
        valid_letters = [chr(65+i) for i in range(len(choices))]

        prompt = make_prompt(sample["query"], choices)
        image_url = pil_to_data_url(sample["decoded_image"])

        print(f"[{idx+1}/{len(data)}] confidence eval")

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

        pred = parse_answer(raw, valid_letters)
        conf = parse_confidence(raw)
        ok = pred == gt

        writer.writerow({
            "idx": idx,
            "ground_truth": gt,
            "prediction": pred,
            "confidence": conf if conf is not None else "",
            "raw_output": raw,
            "correct": ok,
        })
        f.flush()

        print(f"[{idx+1}] pred={pred} gt={gt} conf={conf} correct={ok}")

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print("=" * 80)