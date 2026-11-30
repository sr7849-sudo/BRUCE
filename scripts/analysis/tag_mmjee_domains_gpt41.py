import base64
import csv
import json
import re
import tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/mmjee_gpt41_domain_tags.csv"
)

client = OpenAI()

DOMAINS = [
    "stereochemistry",
    "phase_diagrams",
    "molecular_geometry",
    "titration_curves",
    "symbolic_reasoning",
    "graph_interpretation",
    "coulombic_reasoning",
    "dipole_moments",
    "reaction_mechanisms",
]


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()

    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def make_prompt():
    domain_list = "\n".join([f"- {d}" for d in DOMAINS])

    return f"""You are tagging a chemistry exam question image.

Read the question and options from the image.

Assign domain tags from this fixed list only:
{domain_list}

Return ONLY valid JSON in this format:

{{
  "tags": ["tag1", "tag2"],
  "primary_tag": "tag1",
  "needs_graph_or_diagram": true,
  "reasoning_type": "conceptual|calculation|symbolic|visual|mixed"
}}

Rules:
- Use only tags from the fixed list.
- Use multiple tags if appropriate.
- If no tag fits well, use "symbolic_reasoning".
- Do not include explanation outside JSON.
"""


def parse_json(raw):
    raw = raw.strip()

    try:
        return json.loads(raw)
    except Exception:
        pass

    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    return {
        "tags": ["symbolic_reasoning"],
        "primary_tag": "symbolic_reasoning",
        "needs_graph_or_diagram": None,
        "reasoning_type": "unknown",
    }


print("Loading MMJEE-Eval...")
ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

chem = [
    x for x in ds
    if x["subject"] == "Chemistry"
    and x["language"] == "English"
    and x["requires_image"] is True
]

print(f"Chemistry image questions: {len(chem)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "idx",
    "question_id",
    "subject",
    "question_type",
    "year",
    "paper",
    "answer",
    "tags",
    "primary_tag",
    "needs_graph_or_diagram",
    "reasoning_type",
    "raw_output",
]

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for idx, sample in enumerate(chem):
        print(f"[{idx+1}/{len(chem)}] tagging {sample['question_id']}")

        image_url = pil_to_data_url(sample["image"])
        prompt = make_prompt()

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
                max_output_tokens=200,
            )

            raw = response.output_text.strip()
            parsed = parse_json(raw)

        except Exception as e:
            raw = f"ERROR: {e}"
            parsed = {
                "tags": ["symbolic_reasoning"],
                "primary_tag": "symbolic_reasoning",
                "needs_graph_or_diagram": None,
                "reasoning_type": "unknown",
            }

        tags = parsed.get("tags", ["symbolic_reasoning"])
        tags = [t for t in tags if t in DOMAINS]

        if not tags:
            tags = ["symbolic_reasoning"]

        primary_tag = parsed.get("primary_tag", tags[0])
        if primary_tag not in DOMAINS:
            primary_tag = tags[0]

        row = {
            "idx": idx,
            "question_id": sample["question_id"],
            "subject": sample["subject"],
            "question_type": sample["question_type"],
            "year": sample["year"],
            "paper": sample["paper"],
            "answer": sample["answer"],
            "tags": "|".join(tags),
            "primary_tag": primary_tag,
            "needs_graph_or_diagram": parsed.get("needs_graph_or_diagram", ""),
            "reasoning_type": parsed.get("reasoning_type", ""),
            "raw_output": raw,
        }

        writer.writerow(row)
        f.flush()

print("=" * 80)
print(f"Saved: {OUT_CSV}")
print("=" * 80)