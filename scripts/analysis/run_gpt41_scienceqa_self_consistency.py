import base64
import csv
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"
N_RUNS = 5

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/gpt41_scienceqa_self_consistency_raw.csv"
)

client = OpenAI()


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def make_prompt(question, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    return f"""Answer the chemistry multiple-choice question using the image.

Think carefully internally.

Question:
{question}

Options:
{opts}

Output only the correct option letter."""


def parse_pred(text, valid_letters):
    text = str(text).strip().upper()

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
    and x.get("image", None) is not None
]

print(f"ScienceQA Chemistry image questions: {len(chem)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "idx",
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
        question = sample["question"]
        choices = sample["choices"]
        gt = chr(65 + int(sample["answer"]))
        valid_letters = [chr(65+i) for i in range(len(choices))]
        image_url = pil_to_data_url(sample["image"])
        prompt = make_prompt(question, choices)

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
                    max_output_tokens=16,
                )
                raw = response.output_text.strip()
            except Exception as e:
                raw = f"ERROR: {e}"

            pred = parse_pred(raw, valid_letters)
            ok = pred == gt

            writer.writerow({
                "idx": idx,
                "run_id": run_id,
                "ground_truth": gt,
                "prediction": pred,
                "raw_output": raw,
                "correct": ok,
            })
            f.flush()

print(f"Saved: {OUT_CSV}")