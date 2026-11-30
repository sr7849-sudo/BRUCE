import base64
import csv
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/mathvista/openai_gpt41_mathvista_testmini_multichoice.csv"
)

client = OpenAI()


def pil_to_data_url(image):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()

    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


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


def make_prompt(query):
    return f"""Answer the visual multiple-choice question using the image.

{query}

Output only the correct option letter."""


print("Loading MathVista...")
ds = load_dataset("AI4Math/MathVista", split="testmini")

examples = []
for x in ds:
    if x.get("question_type") != "multi_choice":
        continue
    if x.get("choices") is None:
        continue
    if x.get("decoded_image") is None:
        continue
    examples.append(x)

print(f"MathVista testmini multi-choice examples: {len(examples)}")

rows = []
correct = 0
total = 0

for idx, sample in enumerate(examples):
    image = sample["decoded_image"].convert("RGB")
    choices = sample["choices"]
    answer = str(sample["answer"]).strip()
    query = sample["query"]

    valid_letters = [chr(65+i) for i in range(len(choices))]
    prompt = make_prompt(query)
    image_url = pil_to_data_url(image)

    print(f"[{idx+1}/{len(examples)}] Running...")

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

    pred_letter = parse_pred(raw, valid_letters)
    pred_answer = choices[ord(pred_letter) - 65] if pred_letter in valid_letters else "UNKNOWN"

    ok = (
        str(pred_answer).strip().lower() == answer.lower()
        or pred_letter == answer.upper()
        or raw.strip().lower() == answer.lower()
    )

    correct += int(ok)
    total += 1

    print(
        f"[{idx+1}/{len(examples)}] pred={pred_letter} "
        f"pred_ans={pred_answer!r} gt={answer!r} correct={ok}"
    )

    rows.append({
        "pid": sample.get("pid", ""),
        "model": MODEL_NAME,
        "question_type": sample.get("question_type", ""),
        "answer_type": sample.get("answer_type", ""),
        "task": sample.get("metadata", {}).get("task", ""),
        "context": sample.get("metadata", {}).get("context", ""),
        "grade": sample.get("metadata", {}).get("grade", ""),
        "skills": str(sample.get("metadata", {}).get("skills", "")),
        "question": sample.get("question", ""),
        "query": query,
        "choices": " | ".join(map(str, choices)),
        "ground_truth": answer,
        "prediction_letter": pred_letter,
        "prediction_answer": pred_answer,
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