import ast, csv, re
from pathlib import Path
import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

MODEL_NAME = "Qwen/Qwen2-VL-7B-Instruct"
OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison")
OUT_ALL = OUT_DIR / "qwen2vl7b_mmmu_validation_all_subjects.csv"
OUT_SUBJECT = OUT_DIR / "qwen2vl7b_mmmu_subject_scores.csv"

SUBJECTS = [
    "Chemistry",
    "Physics",
    "Biology",
    "Math",
    "Computer_Science",
    "Art",
]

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

def make_prompt(question, options):
    choices = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])
    return f"""Answer the multiple-choice question using the image.

Question:
{question}

Options:
{choices}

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

print("Loading processor...")
processor = AutoProcessor.from_pretrained(
    MODEL_NAME,
    min_pixels=256*28*28,
    max_pixels=640*28*28,
)

print("Loading model...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
).eval()

rows = []

for subject in SUBJECTS:
    print("=" * 80)
    print(f"Loading subject: {subject}")
    dataset = load_dataset("MMMU/MMMU", subject)
    data = dataset["validation"]

    subject_total = 0
    subject_correct = 0

    for idx, sample in enumerate(data):
        qtype = sample.get("question_type", "")
        if qtype != "multiple-choice":
            continue

        image, image_key = get_first_image(sample)
        if image is None:
            continue

        question = clean_question(sample["question"])
        options = parse_options(sample["options"])
        gt = sample["answer"]
        valid_letters = [chr(65+i) for i in range(len(options))]
        prompt = make_prompt(question, options)

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        raw = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        pred = parse_pred(raw, valid_letters)
        correct = pred == gt

        subject_total += 1
        subject_correct += int(correct)

        print(
            f"[{subject} {idx+1}/{len(data)}] "
            f"id={sample['id']} pred={pred} gt={gt} raw={repr(raw)} correct={correct}"
        )

        rows.append({
            "subject": subject,
            "idx": idx,
            "id": sample["id"],
            "model": "Qwen2-VL-7B-Instruct",
            "question_type": qtype,
            "image_key": image_key,
            "ground_truth": gt,
            "prediction": pred,
            "raw_output": raw,
            "correct": correct,
            "subfield": sample.get("subfield", ""),
            "topic_difficulty": sample.get("topic_difficulty", ""),
            "question": question,
            "options": " | ".join(options),
        })

    acc = subject_correct / subject_total if subject_total else 0
    print(f"SUBJECT RESULT: {subject} {subject_correct}/{subject_total} = {acc:.4f}")

OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(rows)
df.to_csv(OUT_ALL, index=False)

subject_scores = (
    df.groupby("subject")["correct"]
    .agg(["sum", "count", "mean"])
    .reset_index()
    .rename(columns={"sum": "correct", "count": "total", "mean": "accuracy"})
)

subject_scores.to_csv(OUT_SUBJECT, index=False)

print("=" * 80)
print(f"Saved all predictions: {OUT_ALL}")
print(f"Saved subject scores: {OUT_SUBJECT}")
print(subject_scores)