import base64
import csv
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/scienceqa/openai_gpt41_scienceqa_chemistry.csv"
)

client = OpenAI()


def pil_to_data_url(image):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()

    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def make_prompt(question, choices):
    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )

    return f"""Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{opts}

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


print("Loading ScienceQA...")
ds = load_dataset("derek-thomas/ScienceQA", split="test")

chem = [
    x for x in ds
    if str(x["topic"]).lower() == "chemistry"
]

print(f"Chemistry questions: {len(chem)}")

rows = []
correct = 0
total = 0

for idx, sample in enumerate(chem):

    image = sample.get("image", None)

    if image is None:
        continue

    try:
        image = image.convert("RGB")
    except Exception:
        continue

    question = sample["question"]
    choices = sample["choices"]
    gt = chr(65 + int(sample["answer"]))

    valid_letters = [chr(65+i) for i in range(len(choices))]

    prompt = make_prompt(question, choices)
    image_url = pil_to_data_url(image)

    print(f"[{idx+1}/{len(chem)}] Running...")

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
            max_output_tokens=16,
        )

        raw = response.output_text.strip()

    except Exception as e:
        print(f"[{idx+1}] OpenAI error: {e}")
        raw = "ERROR"

    pred = parse_pred(raw, valid_letters)
    ok = pred == gt

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}] pred={pred} gt={gt} raw={repr(raw)} correct={ok}"
    )

    rows.append({
        "idx": idx,
        "model": MODEL_NAME,
        "question": question,
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": ok,
        "choices": " | ".join(choices),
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