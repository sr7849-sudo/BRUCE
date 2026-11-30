import csv
import re
import io
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

DATA_FILE = "hf://datasets/ZehuaZhao/SUPERChem/SUPERChem-500.parquet"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/analysis/internvl_superchem.csv"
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


def to_pil_image(x):
    if isinstance(x, Image.Image):
        return x

    if isinstance(x, dict):
        if "bytes" in x and x["bytes"] is not None:
            return Image.open(io.BytesIO(x["bytes"])).convert("RGB")
        if "path" in x and x["path"] is not None:
            return Image.open(x["path"]).convert("RGB")

    if isinstance(x, str):
        p = Path(x)
        if p.exists():
            return Image.open(p).convert("RGB")

    return None


def load_image(img):
    pil = to_pil_image(img)
    if pil is None:
        raise ValueError(f"Could not convert image field to PIL image: {type(img)}")
    transform = build_transform()
    return torch.stack([transform(pil)])


def get_field(sample, names):
    for name in names:
        if name in sample and sample[name] is not None:
            return sample[name]
    return None


def normalize(x):
    return str(x).strip().upper().replace(" ", "")


def parse_pred(raw):
    text = str(raw).strip().upper()

    m = re.search(r"\b([A-D])\b", text)
    if m:
        return m.group(1)

    letters = re.findall(r"[A-D]", text)
    if letters:
        return letters[0]

    m = re.search(r"-?\d+(?:\.\d+)?", text)
    if m:
        return m.group(0)

    return text.replace(" ", "")


def make_prompt(question=None, options=None):
    if question and options:
        opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(options)])
        return f"""<image>
Answer the chemistry question using the image and text.

Question:
{question}

Options:
{opts}

Output only the final answer. If it is multiple-choice, output only the option letter.

Answer:"""

    if question:
        return f"""<image>
Answer the chemistry question using the image and text.

Question:
{question}

Output only the final answer. If it is multiple-choice, output only the option letter.

Answer:"""

    return """<image>
Read the chemistry question from the image.

Solve it and output only the final answer. If it is multiple-choice, output only the option letter.

Answer:"""


def extract_options(sample):
    options = get_field(sample, [
        "options", "choices", "Options", "Choices",
        "option", "choice", "mc_options"
    ])

    if isinstance(options, list):
        return [str(x) for x in options]

    if isinstance(options, str):
        parts = re.split(r"\b[A-D][\.\)]\s*", options)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) >= 2:
            return parts

    option_groups = [
        ["A", "B", "C", "D"],
        ["a", "b", "c", "d"],
        ["option_a", "option_b", "option_c", "option_d"],
        ["option_A", "option_B", "option_C", "option_D"],
        ["choice_a", "choice_b", "choice_c", "choice_d"],
        ["answer_a", "answer_b", "answer_c", "answer_d"],
    ]

    for group in option_groups:
        vals = []
        for k in group:
            if k in sample and sample[k] is not None and str(sample[k]).strip():
                vals.append(str(sample[k]).strip())
        if len(vals) >= 2:
            return vals

    return None


def summarize_row(row, max_chars=300):
    for k, v in row.items():
        if isinstance(v, Image.Image):
            print(k, type(v), f"PIL image size={v.size}")
        elif isinstance(v, dict) and ("bytes" in v or "path" in v):
            safe = {}
            if "path" in v:
                safe["path"] = v["path"]
            if "bytes" in v:
                safe["bytes"] = f"<{len(v['bytes']) if v['bytes'] else 0} bytes>"
            print(k, type(v), safe)
        else:
            print(k, type(v), str(v)[:max_chars])


print("Loading SUPERChem...")
ds = load_dataset(
    "parquet",
    data_files=DATA_FILE,
    split="train"
)

print(ds)
print("Columns:", ds.column_names)
print("First row summary:")
summarize_row(ds[0])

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
    max_new_tokens=32,
    do_sample=False,
)

rows = []
correct = 0
total = 0
skipped = 0

for idx, sample in enumerate(ds):
    image = get_field(sample, [
        "image", "img", "figure", "diagram", "Image",
        "input_image", "question_image", "image_1"
    ])

    question = get_field(sample, [
        "question", "Question", "problem", "Problem",
        "query", "prompt", "text", "instruction",
        "input", "question_text"
    ])

    answer = get_field(sample, [
        "answer", "Answer", "label", "gt", "gold",
        "correct_answer", "target", "output", "solution"
    ])

    options = extract_options(sample)

    if image is None or answer is None:
        skipped += 1
        print(f"[{idx+1}/{len(ds)}] skipped: image or answer missing")

        if skipped <= 5:
            print("=" * 80)
            print(f"DEBUG skipped idx={idx}")
            print("Available keys:", list(sample.keys()))
            summarize_row(sample)
            print("=" * 80)

        continue

    prompt = make_prompt(question, options)

    try:
        pixel_values = load_image(image).to(torch.bfloat16).cuda()

        with torch.no_grad():
            raw = model.chat(
                tokenizer,
                pixel_values,
                prompt,
                generation_config,
            ).strip()

        pred = parse_pred(raw)
        gt = normalize(answer)

        ok = normalize(pred) == gt

        correct += int(ok)
        total += 1

        print(
            f"[{idx+1}/{len(ds)}] pred={pred} gt={gt} correct={ok}"
        )

        rows.append({
            "idx": idx,
            "question": str(question) if question is not None else "",
            "options": " || ".join(options) if options else "",
            "ground_truth": gt,
            "prediction": pred,
            "raw_output": raw,
            "correct": ok,
        })

    except Exception as e:
        skipped += 1
        print(f"[{idx+1}/{len(ds)}] skipped due to error: {repr(e)}")

        if skipped <= 5:
            print("=" * 80)
            print(f"DEBUG error idx={idx}")
            print("Available keys:", list(sample.keys()))
            summarize_row(sample)
            print("=" * 80)


OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

if len(rows) == 0:
    print("=" * 80)
    print("No rows were evaluated.")
    print("This means image or answer extraction failed for every sample.")
    print("Dataset columns:", ds.column_names)
    print("First row summary:")
    summarize_row(ds[0])
    print("=" * 80)
else:
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

acc = correct / total if total else 0.0

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {acc:.4f}")
print(f"Skipped: {skipped}")
print("=" * 80)