import argparse, base64, csv, re, tempfile, time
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
        crop = img.crop((int(w*frac), int(h*frac), int(w*(1-frac)), int(h*(1-frac))))
        return crop.resize((w, h))
    raise ValueError(perturbation)


def pil_to_data_url(image):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def normalize_gt(ans):
    return "".join(sorted(set(re.findall(r"[A-J]", str(ans).upper()))))


def parse_pred(raw, qtype):
    text = str(raw).upper()
    letters = re.findall(r"\b[A-J]\b", text)

    if not letters:
        letters = [ch for ch in text if ch in "ABCDEFGHIJ"]

    if not letters:
        return "UNKNOWN"

    if qtype == "MCQ-Multiple":
        return "".join(sorted(set(letters)))

    return letters[0]


def make_prompt(qtype):
    if qtype == "MCQ-Multiple":
        return """Answer the MMJEE Chemistry multiple-correct question using the image.

The full question and answer options are in the image.

Output only the correct option letters with no spaces.
Example: AC

Answer:"""

    return """Answer the MMJEE Chemistry multiple-choice question using the image.

The full question and answer options are in the image.

Output only the correct option letter.

Answer:"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perturbation", required=True, choices=["clean", "blur", "low_contrast", "crop", "rotate"])
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--out_dir", default="/scratch/sr7849/vlm_chem_eval/outputs/robustness")
    args = parser.parse_args()

    out_csv = Path(args.out_dir) / f"gpt41_mmjee_{args.perturbation}.csv"
    summary_path = out_csv.with_name(f"gpt41_mmjee_{args.perturbation}_summary.csv")

    ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")

    data = [
        x for x in ds
        if x["subject"] == "Chemistry"
        and x["language"] == "English"
        and x["requires_image"] is True
        and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
        and x.get("image", None) is not None
    ]

    if args.max_samples > 0:
        data = data[:args.max_samples]

    rows, correct, total = [], 0, 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(data):
        qtype = sample["question_type"]
        gt = normalize_gt(sample["answer"])

        image = perturb_image(sample["image"], args.perturbation)
        image_url = pil_to_data_url(image)
        prompt = make_prompt(qtype)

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

        pred = parse_pred(raw, qtype)
        ok = pred == gt

        correct += int(ok)
        total += 1

        rows.append({
            "idx": idx,
            "question_id": sample.get("question_id", ""),
            "model": "GPT-4.1",
            "dataset": "MMJEE-Chemistry-MCQ",
            "perturbation": args.perturbation,
            "question_type": qtype,
            "ground_truth": gt,
            "prediction": pred,
            "correct": ok,
            "latency_sec": latency,
            "raw_output": raw,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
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
            "dataset": "MMJEE-Chemistry-MCQ",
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