import argparse
import ast
import csv
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForCausalLM, GenerationConfig

MODEL_NAME = "allenai/Molmo-7B-D-0924"

PROMPTS = {
    "p1_direct": """Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{choices}

Output only the correct option letter.
Answer:""",

    "p2_zero_shot_cot": """Solve the chemistry problem step-by-step internally using the image.

Question:
{question}

Options:
{choices}

Think carefully step-by-step before selecting the final answer.

Output only the final answer letter.
Answer:""",

    "p3_expert_persona": """You are a PhD-level chemistry expert specializing in scientific visual reasoning.

Analyze the image and chemistry concepts carefully.

Question:
{question}

Options:
{choices}

Output only the correct answer letter.
Answer:""",

    "p4_rationale_fewshot": """Example:

Question:
A hydrocarbon contains a carbon-carbon double bond. Which functional group classification best matches this molecule?

Options:
A. Alkane
B. Alkene
C. Alkyne
D. Alcohol

Reasoning:
A carbon-carbon double bond is characteristic of an alkene functional group.

Answer: B

Now solve the following chemistry problem.

Question:
{question}

Options:
{choices}

Think through the chemistry reasoning internally.

Output only the final answer letter.
Answer:""",

    "p5_criteria_scaffold": """You are answering a chemistry visual question.

Before choosing, inspect the image for:
- molecular structure and bonding
- stereochemistry / chirality
- functional groups
- reaction arrows or products
- graphs, tables, labels, or equations
- numerical values and units

Use these visual cues to match the correct option.

Question:
{question}

Options:
{choices}

Output only the correct option letter.
Answer:""",
}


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


def make_prompt(prompt_id, question, options):
    choices = "\n".join(
        f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)
    )
    return PROMPTS[prompt_id].format(question=question, choices=choices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_id", required=True, choices=list(PROMPTS.keys()))
    parser.add_argument("--out_dir", default="/scratch/sr7849/vlm_chem_eval/outputs/prompt_ablation")
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"molmo7bd_mmmuchem_{args.split}_{args.prompt_id}.csv"

    print("Loading dataset...")
    dataset = load_dataset("MMMU/MMMU", "Chemistry")
    data = dataset[args.split]

    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float16
    ).cuda().eval()

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id

    generation_config = GenerationConfig(
        max_new_tokens=3,
        do_sample=False,
        temperature=0.0,
        eos_token_id=processor.tokenizer.eos_token_id,
        pad_token_id=pad_token_id,
    )

    rows = []
    mcq_total = 0
    mcq_correct = 0
    open_total = 0

    print(f"Running prompt: {args.prompt_id}")
    print(f"Samples: {len(data)}")

    for idx, sample in enumerate(data):
        image, image_key = get_first_image(sample)
        if image is None:
            continue

        qtype = sample.get("question_type", "")
        question = clean_question(sample["question"])
        gt = sample["answer"]

        if qtype != "multiple-choice":
            open_total += 1
            rows.append({
                "idx": idx,
                "id": sample["id"],
                "question_type": qtype,
                "image_key": image_key,
                "ground_truth": gt,
                "prediction": "",
                "raw_output": "",
                "correct": "",
                "prompt_id": args.prompt_id,
                "subfield": sample.get("subfield", ""),
                "topic_difficulty": sample.get("topic_difficulty", ""),
                "question": question,
                "options": "",
            })
            continue

        options = parse_options(sample["options"])
        valid_letters = [chr(65+i) for i in range(len(options))]
        prompt = make_prompt(args.prompt_id, question, options)

        inputs = processor.process(images=[image], text=prompt)

        batch = {}
        for k, v in inputs.items():
            v = v.unsqueeze(0).to(model.device)
            if torch.is_floating_point(v):
                v = v.to(torch.float16)
            batch[k] = v

        with torch.no_grad():
            output = model.generate_from_batch(
                batch,
                generation_config=generation_config,
            )

        input_len = batch["input_ids"].shape[1]
        generated = processor.tokenizer.decode(
            output[0, input_len:],
            skip_special_tokens=True
        ).strip()

        if not generated:
            generated = processor.tokenizer.decode(output[0], skip_special_tokens=True).strip()

        pred = parse_pred(generated, valid_letters)
        correct = pred == gt

        mcq_total += 1
        mcq_correct += int(correct)

        print(
            f"[{idx+1}/{len(data)}] id={sample['id']} "
            f"pred={pred} gt={gt} raw={repr(generated)} correct={correct}"
        )

        rows.append({
            "idx": idx,
            "id": sample["id"],
            "question_type": qtype,
            "image_key": image_key,
            "ground_truth": gt,
            "prediction": pred,
            "raw_output": generated,
            "correct": correct,
            "prompt_id": args.prompt_id,
            "subfield": sample.get("subfield", ""),
            "topic_difficulty": sample.get("topic_difficulty", ""),
            "question": question,
            "options": " | ".join(options),
        })

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    acc = mcq_correct / mcq_total if mcq_total else 0.0

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Prompt: {args.prompt_id}")
    print(f"MCQ total: {mcq_total}")
    print(f"MCQ correct: {mcq_correct}")
    print(f"MCQ accuracy: {acc:.4f}")
    print(f"Open-ended skipped/saved: {open_total}")
    print("=" * 80)


if __name__ == "__main__":
    main()