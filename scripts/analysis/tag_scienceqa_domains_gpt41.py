import csv
import json
import re
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"

OUT_CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/scienceqa_gpt41_domain_tags.csv"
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


def make_prompt(question, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    domains = "\n".join([f"- {d}" for d in DOMAINS])

    return f"""You are tagging a chemistry multiple-choice question.

Question:
{question}

Options:
{opts}

Assign domain tags from this fixed list only:
{domains}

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


print("Loading ScienceQA...")
ds = load_dataset("derek-thomas/ScienceQA", split="test")

chem = [
    x for x in ds
    if str(x["topic"]).lower() == "chemistry"
]

print(f"ScienceQA Chemistry questions: {len(chem)}")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "idx",
    "question",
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
        question = sample["question"]
        choices = sample["choices"]

        print(f"[{idx+1}/{len(chem)}] tagging")

        try:
            response = client.responses.create(
                model=MODEL_NAME,
                input=make_prompt(question, choices),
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

        primary = parsed.get("primary_tag", tags[0])
        if primary not in DOMAINS:
            primary = tags[0]

        writer.writerow({
            "idx": idx,
            "question": question,
            "tags": "|".join(tags),
            "primary_tag": primary,
            "needs_graph_or_diagram": parsed.get("needs_graph_or_diagram", ""),
            "reasoning_type": parsed.get("reasoning_type", ""),
            "raw_output": raw,
        })
        f.flush()

print(f"Saved: {OUT_CSV}")