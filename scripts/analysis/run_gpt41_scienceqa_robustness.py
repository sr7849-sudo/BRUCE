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
        frac = 0.08
        cropped = img.crop((int(w*frac), int(h*frac), int(w*(1-frac)), int(h*(1-frac))))
        return cropped.resize((w, h))

    raise ValueError(f"Unknown perturbation: {perturbation}")


def pil_to_data_url(image):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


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


def make_prompt(question, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    return f"""Answer the chemistry multiple-choice question using the image.

Question:
{question}

Options:
{opts}

Output only the correct option letter."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perturbation", required=True, choices=["clean", "blur", "low_contrast", "crop", "rotate"])
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--out_dir", default="/scratch/sr7849/vlm_chem_eval/outputs/robustness")
    args = parser.parse_args()

    out_csv = Path(args.out_dir) / f"gpt41_scienceqa_{args.perturbation}.csv"
    summary_path = out_csv.with_name(f"gpt41_scienceqa_{args.perturbation}_summary.csv")

    print("Loading ScienceQA...")
    ds = load_dataset("derek-thomas/ScienceQA", split="test")

    data = [
        x for x in ds
        if str(x["topic"]).lower() == "chemistry"
        and x.get("image", None) is not None
    ]

    if args.max_samples > 0:
        data = data[:args.max_samples]

    print(f"ScienceQA Chemistry image questions: {len(data)}")
    print(f"Perturbation: {args.perturbation}")

    rows = []
    correct = 0
    total = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(data):
        question = sample["question"]
        choices = sample["choices"]

        gt = chr(65 + int(sample["answer"]))
        valid_letters = [chr(65+i) for i in range(len(choices))]

        image = perturb_image(sample["image"], args.perturbation)
        image_url = pil_to_data_url(image)
        prompt = make_prompt(question, choices)

        start = time.perf_counter()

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
                max_output_tokens=16,
            )
            raw = response.output_text.strip()

            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "input_tokens", None) if usage else None
            output_tokens = getattr(usage, "output_tokens", None) if usage else None
            total_tokens = getattr(usage, "total_tokens", None) if usage else None

        except Exception as e:
            raw = f"ERROR: {e}"
            input_tokens = output_tokens = total_tokens = None

        latency = time.perf_counter() - start

        pred = parse_pred(raw, valid_letters)
        ok = pred == gt

        correct += int(ok)
        total += 1

        rows.append({
            "idx": idx,
            "model": "GPT-4.1",
            "dataset": "ScienceQA-Chemistry",
            "perturbation": args.perturbation,
            "ground_truth": gt,
            "prediction": pred,
            "correct": ok,
            "latency_sec": latency,
            "raw_output": raw,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "question": question,
            "choices": " | ".join(choices),
        })

        print(f"[{idx+1}/{len(data)}] {args.perturbation} pred={pred} gt={gt} correct={ok}")

    benchmark_time = time.perf_counter() - start_all

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "dataset", "perturbation", "num_questions", "correct",
            "accuracy", "accuracy_percent", "benchmark_time_sec", "avg_latency_sec",
            "peak_vram_allocated_gb", "peak_vram_reserved_gb",
            "avg_input_tokens", "avg_output_tokens", "avg_total_tokens",
        ])
        writer.writeheader()
        writer.writerow({
            "model": "GPT-4.1",
            "dataset": "ScienceQA-Chemistry",
            "perturbation": args.perturbation,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": correct / total * 100 if total else 0,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
            "peak_vram_allocated_gb": "API",
            "peak_vram_reserved_gb": "API",
            "avg_input_tokens": sum([(r["input_tokens"] or 0) for r in rows]) / len(rows),
            "avg_output_tokens": sum([(r["output_tokens"] or 0) for r in rows]) / len(rows),
            "avg_total_tokens": sum([(r["total_tokens"] or 0) for r in rows]) / len(rows),
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_path}")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {correct / total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()