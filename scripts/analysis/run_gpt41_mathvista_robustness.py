import argparse
import base64
import csv
import re
import tempfile
import time
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI
from PIL import ImageEnhance, ImageFilter

MODEL_NAME = "gpt-4.1"
client = OpenAI()


def perturb_image(img, perturbation):
    img = img.convert("RGB")

    if perturbation == "clean":
        return img

    if perturbation == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))

    if perturbation == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(0.45)

    if perturbation == "rotate":
        return img.rotate(8, expand=True, fillcolor=(255, 255, 255))

    if perturbation == "crop":
        w, h = img.size
        crop_frac = 0.08
        left = int(w * crop_frac)
        top = int(h * crop_frac)
        right = int(w * (1 - crop_frac))
        bottom = int(h * (1 - crop_frac))
        cropped = img.crop((left, top, right, bottom))
        return cropped.resize((w, h))

    raise ValueError(f"Unknown perturbation: {perturbation}")


def pil_to_data_url(image):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def get_gt_letter(answer, choices):
    ans = str(answer).strip()
    valid_letters = [chr(65+i) for i in range(len(choices))]

    if ans.upper() in valid_letters:
        return ans.upper()

    if ans.isdigit():
        idx = int(ans)
        if 0 <= idx < len(choices):
            return chr(65 + idx)

    for i, choice in enumerate(choices):
        if str(choice).strip().lower() == ans.lower():
            return chr(65 + i)

    for i, choice in enumerate(choices):
        if ans.lower() in str(choice).strip().lower():
            return chr(65 + i)

    return ans.upper()


def parse_pred(raw, valid_letters):
    text = str(raw).strip().upper()

    if text in valid_letters:
        return text

    m = re.search(r"\b([A-Z])\b", text)
    if m and m.group(1) in valid_letters:
        return m.group(1)

    for ch in text:
        if ch in valid_letters:
            return ch

    return "UNKNOWN"


def make_prompt(query, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

    return f"""Answer the MathVista multiple-choice visual reasoning question using the image.

Question:
{query}

Options:
{opts}

Output only the correct option letter."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perturbation", required=True,
                        choices=["clean", "blur", "low_contrast", "crop", "rotate"])
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--out_dir", default="/scratch/sr7849/vlm_chem_eval/outputs/robustness")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"gpt41_mathvista_{args.perturbation}.csv"

    print("Loading MathVista...")
    ds = load_dataset("AI4Math/MathVista", split="testmini")

    data = [
        x for x in ds
        if x["question_type"] == "multi_choice"
        and x.get("decoded_image", None) is not None
        and x.get("choices", None) is not None
    ]

    if args.max_samples > 0:
        data = data[:args.max_samples]

    rows = []
    correct = 0
    total = 0

    for idx, sample in enumerate(data):
        choices = sample["choices"]
        valid_letters = [chr(65+i) for i in range(len(choices))]
        gt = get_gt_letter(sample["answer"], choices)

        image = perturb_image(sample["decoded_image"], args.perturbation)
        image_url = pil_to_data_url(image)

        prompt = make_prompt(sample["query"], choices)

        start = time.perf_counter()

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
            raw = f"ERROR: {e}"

        latency = time.perf_counter() - start

        pred = parse_pred(raw, valid_letters)
        ok = pred == gt

        correct += int(ok)
        total += 1

        rows.append({
            "idx": idx,
            "model": "GPT-4.1",
            "dataset": "MathVista-MCQ",
            "perturbation": args.perturbation,
            "ground_truth": gt,
            "prediction": pred,
            "correct": ok,
            "latency_sec": latency,
            "raw_output": raw,
            "metadata": str(sample.get("metadata", "")),
        })

        print(f"[{idx+1}/{len(data)}] {args.perturbation} pred={pred} gt={gt} correct={ok}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_csv = out_csv.with_name(f"gpt41_mathvista_{args.perturbation}_summary.csv")

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "dataset", "perturbation", "num_questions", "correct", "accuracy", "accuracy_percent", "avg_latency_sec"
        ])
        writer.writeheader()
        writer.writerow({
            "model": "GPT-4.1",
            "dataset": "MathVista-MCQ",
            "perturbation": args.perturbation,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": correct / total * 100 if total else 0,
            "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Accuracy: {correct}/{total} = {correct/total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()