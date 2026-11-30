import argparse
import csv
import re
import time
from pathlib import Path

import torch
import torchvision.transforms as T
from datasets import load_dataset
from PIL import ImageEnhance, ImageFilter
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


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
        cropped = img.crop((
            int(w * crop_frac),
            int(h * crop_frac),
            int(w * (1 - crop_frac)),
            int(h * (1 - crop_frac)),
        ))
        return cropped.resize((w, h))

    raise ValueError(f"Unknown perturbation: {perturbation}")


def build_transform(input_size=448):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image(img):
    transform = build_transform()
    return torch.stack([transform(img)])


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


def make_prompt(query, choices):
    opts = "\n".join(
        [f"{chr(65+i)}. {c}" for i, c in enumerate(choices)]
    )

    return f"""<image>
Answer the MathVista multiple-choice visual reasoning question using the image.

Question:
{query}

Options:
{opts}

Output only the correct option letter.

Answer:"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--perturbation",
        required=True,
        choices=["clean", "blur", "low_contrast", "crop", "rotate"],
    )
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument(
        "--out_dir",
        default="/scratch/sr7849/vlm_chem_eval/outputs/robustness",
    )
    args = parser.parse_args()

    out_csv = Path(args.out_dir) / f"internvl_mathvista_{args.perturbation}.csv"
    summary_path = out_csv.with_name(
        f"internvl_mathvista_{args.perturbation}_summary.csv"
    )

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

    print(f"MathVista MCQ samples: {len(data)}")
    print(f"Perturbation: {args.perturbation}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_fast=False,
    )

    print("Loading model...")
    model_load_start = time.perf_counter()

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        trust_remote_code=True,
    ).eval().cuda()

    torch.cuda.synchronize()
    model_load_time = time.perf_counter() - model_load_start

    generation_config = dict(
        max_new_tokens=8,
        do_sample=False,
    )

    torch.cuda.reset_peak_memory_stats()

    rows = []
    correct = 0
    total = 0
    start_all = time.perf_counter()

    for idx, sample in enumerate(data):
        query = sample["query"]
        choices = sample["choices"]

        gt = get_gt_letter(sample["answer"], choices)
        valid_letters = [chr(65+i) for i in range(len(choices))]

        prompt = make_prompt(query, choices)
        image = perturb_image(sample["decoded_image"], args.perturbation)
        pixel_values = load_image(image).to(torch.bfloat16).cuda()

        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.no_grad():
            raw = model.chat(
                tokenizer,
                pixel_values,
                prompt,
                generation_config,
            ).strip()

        torch.cuda.synchronize()
        latency = time.perf_counter() - start

        pred = parse_pred(raw, valid_letters)
        ok = pred == gt

        correct += int(ok)
        total += 1

        output_tokens_est = len(
            tokenizer.encode(raw, add_special_tokens=False)
        )

        rows.append({
            "idx": idx,
            "model": "InternVL2.5-8B",
            "dataset": "MathVista-MCQ",
            "perturbation": args.perturbation,
            "question_type": sample["question_type"],
            "answer_type": sample["answer_type"],
            "ground_truth": gt,
            "prediction": pred,
            "raw_output": raw,
            "correct": ok,
            "latency_sec": latency,
            "output_tokens_est": output_tokens_est,
            "tokens_per_sec_est": output_tokens_est / latency if latency > 0 else 0,
            "query": query,
            "choices": " | ".join(map(str, choices)),
            "metadata": str(sample.get("metadata", "")),
        })

        print(
            f"[{idx+1}/{len(data)}] {args.perturbation} "
            f"pred={pred} gt={gt} correct={ok} latency={latency:.3f}s"
        )

    benchmark_time = time.perf_counter() - start_all

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model",
            "dataset",
            "perturbation",
            "num_questions",
            "correct",
            "accuracy",
            "accuracy_percent",
            "model_load_time_sec",
            "benchmark_time_sec",
            "avg_latency_sec",
            "peak_vram_allocated_gb",
            "peak_vram_reserved_gb",
            "avg_tokens_per_sec_est",
        ])
        writer.writeheader()
        writer.writerow({
            "model": "InternVL2.5-8B",
            "dataset": "MathVista-MCQ",
            "perturbation": args.perturbation,
            "num_questions": total,
            "correct": correct,
            "accuracy": correct / total if total else 0,
            "accuracy_percent": (correct / total * 100) if total else 0,
            "model_load_time_sec": model_load_time,
            "benchmark_time_sec": benchmark_time,
            "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
            "peak_vram_allocated_gb": peak_vram_gb,
            "peak_vram_reserved_gb": peak_reserved_gb,
            "avg_tokens_per_sec_est": sum(r["tokens_per_sec_est"] for r in rows) / len(rows),
        })

    print("=" * 80)
    print(f"Saved: {out_csv}")
    print(f"Saved summary: {summary_path}")
    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {correct / total if total else 0:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()