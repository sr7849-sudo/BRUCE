import ast
import csv
import re
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"
OUT_CSV = Path("/scratch/sr7849/vlm_chem_eval/outputs/model_comparison/internvl25_8b_mmmuchem_routed_prompt.csv")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image_from_pil(image, input_size=448):
    transform = build_transform(input_size=input_size)
    image = image.resize((input_size, input_size))
    return torch.stack([transform(image)])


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


def route_question(question, options):
    text = (question + " " + " ".join(options)).lower()

    if any(k in text for k in [
        "titration curve", "phase diagram", "curve", "graph",
        "diagram", "point", "table", "figure"
    ]):
        return "graph_or_diagram"

    if any(k in text for k in [
        "stereoisomer", "stereoisomers", "isomer", "chiral",
        "chirality", "cis", "trans", "newmann", "configuration"
    ]):
        return "stereochemistry"

    if any(k in text for k in [
        "enthalpy", "vapor pressure", "least squares", "calculate",
        "kj/mol", "pressure", "concentration", "moles", "ph"
    ]):
        return "numerical_reasoning"

    if any(k in text for k in [
        "structural formula", "geometry", "bond angle", "planar",
        "dipole moment", "monosaccharide", "aldotetrose",
        "aldopentose", "ketopentose", "ketohexose", "lewis structure"
    ]):
        return "molecular_structure"

    return "general_chemistry"


def make_prompt(route, question, options):
    choices = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

    if route == "graph_or_diagram":
        instruction = """You are solving a chemistry visual reasoning question involving a graph, curve, diagram, table, or labeled figure.

Inspect the image carefully:
1. Identify axes, labels, points, regions, or curve shape.
2. Determine what chemical concept the visual represents.
3. Match the visual evidence to the answer choices.

Output only the final option letter."""

    elif route == "stereochemistry":
        instruction = """You are solving a stereochemistry question.

Inspect the molecular structure carefully:
1. Identify chiral centers, stereocenters, symmetry, cis/trans relationships, or Newman projections.
2. Determine the stereochemical relationship or count.
3. Match the result to the answer choices.

Output only the final option letter."""

    elif route == "numerical_reasoning":
        instruction = """You are solving a quantitative chemistry question.

Use the image/table/question carefully:
1. Identify the given numerical values and units.
2. Determine the relevant chemistry relationship.
3. Perform the calculation internally.
4. Match the numerical result to the closest answer choice.

Output only the final option letter."""

    elif route == "molecular_structure":
        instruction = """You are solving a molecular structure reasoning question.

Inspect the structure carefully:
1. Identify atoms, bonds, functional groups, geometry, charge, and molecular arrangement.
2. Determine the relevant structural or bonding property.
3. Match the structure-based conclusion to the answer choices.

Output only the final option letter."""

    else:
        instruction = """You are solving a chemistry multiple-choice question using the image.

Analyze the image and chemistry concepts carefully.

Output only the final option letter."""

    return f"""<image>
{instruction}

Question:
{question}

Options:
{choices}

Answer:"""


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


print("Loading dataset...")
dataset = load_dataset("MMMU/MMMU", "Chemistry")
data = dataset["validation"]

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    use_fast=False,
)

print("Loading InternVL model...")
model = AutoModel.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    use_flash_attn=False,
    trust_remote_code=True,
).eval().cuda()

generation_config = dict(
    max_new_tokens=8,
    do_sample=False,
)

rows = []
mcq_total = 0
mcq_correct = 0
route_stats = {}

print("Running InternVL2.5-8B chemistry-aware routed prompting...")

for idx, sample in enumerate(data):
    image, image_key = get_first_image(sample)
    if image is None:
        continue

    qtype = sample.get("question_type", "")
    if qtype != "multiple-choice":
        continue

    question = clean_question(sample["question"])
    options = parse_options(sample["options"])
    gt = sample["answer"]

    valid_letters = [chr(65+i) for i in range(len(options))]
    route = route_question(question, options)
    prompt = make_prompt(route, question, options)

    pixel_values = load_image_from_pil(image, input_size=448).to(torch.bfloat16).cuda()

    with torch.no_grad():
        raw = model.chat(
            tokenizer,
            pixel_values,
            prompt,
            generation_config,
        ).strip()

    pred = parse_pred(raw, valid_letters)
    correct = pred == gt

    mcq_total += 1
    mcq_correct += int(correct)

    if route not in route_stats:
        route_stats[route] = [0, 0]
    route_stats[route][0] += int(correct)
    route_stats[route][1] += 1

    print(
        f"[{idx+1}/{len(data)}] id={sample['id']} "
        f"route={route} pred={pred} gt={gt} raw={repr(raw)} correct={correct}"
    )

    rows.append({
        "idx": idx,
        "id": sample["id"],
        "model": "InternVL2.5-8B",
        "prompt_type": "chemistry_aware_routed",
        "route": route,
        "question_type": qtype,
        "image_key": image_key,
        "ground_truth": gt,
        "prediction": pred,
        "raw_output": raw,
        "correct": correct,
        "question": question,
        "options": " | ".join(options),
        "prompt": prompt,
    })

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

acc = mcq_correct / mcq_total if mcq_total else 0.0

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print(f"MCQ correct: {mcq_correct}/{mcq_total}")
print(f"MCQ accuracy: {acc:.4f}")
print("\nRoute breakdown:")
for route, (c, t) in route_stats.items():
    print(f"{route}: {c}/{t} = {c/t:.4f}")
print("=" * 80)