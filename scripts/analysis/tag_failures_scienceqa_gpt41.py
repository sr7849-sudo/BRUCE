import base64, csv, json, re, tempfile
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from openai import OpenAI

MODEL_NAME = "gpt-4.1"
client = OpenAI()

PRED_CSV = "/scratch/sr7849/vlm_chem_eval/outputs/scienceqa/openai_gpt41_scienceqa_chemistry.csv"
OUT_CSV = "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/gpt41_scienceqa_failure_taxonomy.csv"

FAILURE_TYPES = [
    "ocr_or_visual_parsing",
    "diagram_graph_interpretation",
    "molecular_structure_reasoning",
    "symbolic_reasoning",
    "numerical_reasoning",
    "chemistry_concept_error",
    "distractor_confusion",
    "answer_formatting",
    "hallucination",
]


def pil_to_data_url(image):
    image = image.convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def parse_json(raw):
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {"failure_type": "chemistry_concept_error", "confidence": 0.5, "brief_reason": "parse_failed"}


def make_prompt(question, choices, gt, pred):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    types = "\n".join([f"- {x}" for x in FAILURE_TYPES])

    return f"""You are analyzing a failed chemistry VLM prediction.

Question:
{question}

Options:
{opts}

Ground truth: {gt}
Model prediction: {pred}

Classify the main failure type using exactly one label from:
{types}

Return ONLY valid JSON:
{{
  "failure_type": "label",
  "confidence": 0.0,
  "brief_reason": "short reason"
}}
"""


print("Loading predictions...")
preds = pd.read_csv(PRED_CSV)
preds["correct"] = preds["correct"].astype(str).str.lower().isin(["true", "1"])
wrong = preds[~preds["correct"]].copy()
wrong = wrong.reset_index(drop=False).rename(columns={"index": "csv_row"})

print("Loading ScienceQA...")
ds = load_dataset("derek-thomas/ScienceQA", split="test")
chem = [x for x in ds if str(x["topic"]).lower() == "chemistry" and x.get("image") is not None]

Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    fieldnames = ["idx", "ground_truth", "prediction", "failure_type", "confidence", "brief_reason", "raw_output"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for _, row in wrong.iterrows():
        csv_row = int(row["csv_row"])
        sample = chem[csv_row]
        idx = csv_row

        gt = row["ground_truth"]
        pred = row["prediction"]

        prompt = make_prompt(sample["question"], sample["choices"], gt, pred)
        image_url = pil_to_data_url(sample["image"])

        print(f"Tagging wrong idx={idx}, gt={gt}, pred={pred}")

        try:
            response = client.responses.create(
                model=MODEL_NAME,
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": image_url},
                    ],
                }],
                temperature=0,
                max_output_tokens=160,
            )
            raw = response.output_text.strip()
            parsed = parse_json(raw)
        except Exception as e:
            raw = f"ERROR: {e}"
            parsed = {"failure_type": "chemistry_concept_error", "confidence": 0.0, "brief_reason": raw}

        ft = parsed.get("failure_type", "chemistry_concept_error")
        if ft not in FAILURE_TYPES:
            ft = "chemistry_concept_error"

        writer.writerow({
            "idx": idx,
            "ground_truth": gt,
            "prediction": pred,
            "failure_type": ft,
            "confidence": parsed.get("confidence", ""),
            "brief_reason": parsed.get("brief_reason", ""),
            "raw_output": raw,
        })
        f.flush()

print(f"Saved: {OUT_CSV}")