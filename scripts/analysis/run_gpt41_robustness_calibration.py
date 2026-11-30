import argparse, base64, csv, re, tempfile
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI
from PIL import ImageEnhance, ImageFilter

client = OpenAI()
MODEL = "gpt-4.1"

PERTURBS = ["clean", "blur", "low_contrast", "crop", "rotate"]


def perturb_image(img, p):
    img = img.convert("RGB")
    if p == "clean":
        return img
    if p == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if p == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(0.45)
    if p == "rotate":
        return img.rotate(8, expand=True, fillcolor=(255,255,255))
    if p == "crop":
        w, h = img.size
        frac = 0.08
        crop = img.crop((int(w*frac), int(h*frac), int(w*(1-frac)), int(h*(1-frac))))
        return crop.resize((w, h))
    raise ValueError(p)


def pil_to_data_url(img):
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        img.save(tmp.name)
        data = Path(tmp.name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def parse_answer(raw, valid):
    text = str(raw).upper()
    m = re.search(r"ANSWER\s*:\s*([A-J]+)", text)
    if m:
        ans = "".join(ch for ch in m.group(1) if ch in valid)
        if ans:
            return "".join(sorted(set(ans)))
    letters = [ch for ch in text if ch in valid]
    return "".join(sorted(set(letters))) if letters else "UNKNOWN"


def parse_conf(raw):
    m = re.search(r"CONFIDENCE\s*:\s*([01](?:\.\d+)?)", str(raw), re.I)
    if m:
        return max(0.0, min(1.0, float(m.group(1))))
    nums = re.findall(r"\b(?:0(?:\.\d+)?|1(?:\.0+)?)\b", str(raw))
    return float(nums[-1]) if nums else ""


def get_mathvista_gt(answer, choices):
    ans = str(answer).strip()
    valid = [chr(65+i) for i in range(len(choices))]
    if ans.upper() in valid:
        return ans.upper()
    if ans.isdigit() and int(ans) < len(choices):
        return chr(65 + int(ans))
    for i, c in enumerate(choices):
        if str(c).strip().lower() == ans.lower():
            return chr(65+i)
    return ans.upper()


def load_data(dataset):
    if dataset == "scienceqa":
        ds = load_dataset("derek-thomas/ScienceQA", split="test")
        return [
            {
                "idx": i,
                "image": x["image"],
                "question": x["question"],
                "choices": x["choices"],
                "gt": chr(65 + int(x["answer"])),
                "valid": [chr(65+j) for j in range(len(x["choices"]))],
            }
            for i, x in enumerate(ds)
            if str(x["topic"]).lower() == "chemistry" and x.get("image") is not None
        ]

    if dataset == "mathvista":
        ds = load_dataset("AI4Math/MathVista", split="testmini")
        rows = []
        for i, x in enumerate(ds):
            if x["question_type"] == "multi_choice" and x.get("decoded_image") is not None and x.get("choices") is not None:
                choices = x["choices"]
                rows.append({
                    "idx": len(rows),
                    "image": x["decoded_image"],
                    "question": x["query"],
                    "choices": choices,
                    "gt": get_mathvista_gt(x["answer"], choices),
                    "valid": [chr(65+j) for j in range(len(choices))],
                })
        return rows

    raise ValueError("Use dataset=scienceqa or mathvista for calibration first.")


def make_prompt(q, choices):
    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
    return f"""Answer the visual multiple-choice question using the image.

Question:
{q}

Options:
{opts}

Return ONLY:
Answer: <letter>
Confidence: <number from 0 to 1>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scienceqa", "mathvista"])
    ap.add_argument("--perturbation", required=True, choices=PERTURBS)
    ap.add_argument("--max_samples", type=int, default=-1)
    ap.add_argument("--out_dir", default="/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics")
    args = ap.parse_args()

    data = load_data(args.dataset)
    if args.max_samples > 0:
        data = data[:args.max_samples]

    out = Path(args.out_dir) / f"gpt41_{args.dataset}_{args.perturbation}_calibration_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for k, s in enumerate(data):
        img = perturb_image(s["image"], args.perturbation)
        prompt = make_prompt(s["question"], s["choices"])

        try:
            resp = client.responses.create(
                model=MODEL,
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": pil_to_data_url(img)},
                    ],
                }],
                temperature=0,
                max_output_tokens=64,
            )
            raw = resp.output_text.strip()
        except Exception as e:
            raw = f"ERROR: {e}"

        pred = parse_answer(raw, s["valid"])
        conf = parse_conf(raw)
        correct = pred == s["gt"]

        rows.append({
            "idx": s["idx"],
            "dataset": args.dataset,
            "perturbation": args.perturbation,
            "ground_truth": s["gt"],
            "prediction": pred,
            "confidence": conf,
            "correct": correct,
            "raw_output": raw,
        })

        print(f"[{k+1}/{len(data)}] {args.dataset} {args.perturbation} pred={pred} gt={s['gt']} conf={conf} correct={correct}")

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", out)


if __name__ == "__main__":
    main()