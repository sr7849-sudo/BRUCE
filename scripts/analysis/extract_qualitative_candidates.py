import csv
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from PIL import ImageDraw, ImageEnhance, ImageFilter


OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/qualitative")
IMG_DIR = OUT_DIR / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)


DATASETS = {
    "mathvista": {
        "csvs": {
            "GPT-4.1": "/scratch/sr7849/vlm_chem_eval/outputs/mathvista/gpt41_mathvista_mcq.csv",
            "InternVL2.5-8B": "/scratch/sr7849/vlm_chem_eval/outputs/mathvista/internvl_mathvista_mcq.csv",
            "LLaVA-NeXT-Mistral-7B": "/scratch/sr7849/vlm_chem_eval/outputs/mathvista/llava_mathvista_mcq.csv",
        },
        "robustness": {
            "GPT-4.1": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/gpt41_mathvista_{pert}.csv",
            "InternVL2.5-8B": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/internvl_mathvista_{pert}.csv",
            "LLaVA-NeXT-Mistral-7B": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/llava_mathvista_{pert}.csv",
        },
    },
    "scienceqa": {
        "csvs": {
            "GPT-4.1": "/scratch/sr7849/vlm_chem_eval/outputs/scienceqa/openai_gpt41_scienceqa_chemistry.csv",
            "InternVL2.5-8B": "/scratch/sr7849/vlm_chem_eval/outputs/scienceqa/internvl_scienceqa_chemistry.csv",
            "LLaVA-NeXT-Mistral-7B": "/scratch/sr7849/vlm_chem_eval/outputs/scienceqa/llava_scienceqa_chemistry.csv",
        },
        "robustness": {
            "GPT-4.1": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/gpt41_scienceqa_{pert}.csv",
            "InternVL2.5-8B": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/internvl_scienceqa_{pert}.csv",
            "LLaVA-NeXT-Mistral-7B": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/llava_scienceqa_{pert}.csv",
        },
    },
    "mmjee": {
        "csvs": {
            "GPT-4.1": "/scratch/sr7849/vlm_chem_eval/outputs/analysis/openai_gpt41_mmjee_chemistry_mcq.csv",
            "InternVL2.5-8B": "/scratch/sr7849/vlm_chem_eval/outputs/analysis/internvl_mmjee_chemistry_mcq.csv",
            "LLaVA-NeXT-Mistral-7B": "/scratch/sr7849/vlm_chem_eval/outputs/analysis/llava_mmjee_chemistry_mcq.csv",
        },
        "robustness": {
            "GPT-4.1": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/gpt41_mmjee_{pert}.csv",
            "InternVL2.5-8B": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/internvl_mmjee_{pert}.csv",
            "LLaVA-NeXT-Mistral-7B": "/scratch/sr7849/vlm_chem_eval/outputs/robustness/llava_mmjee_{pert}.csv",
        },
    },
}

PERTURBATIONS = ["blur", "low_contrast", "crop", "rotate"]


def safe_name(text):
    return (
        str(text)
        .replace(" ", "_")
        .replace("/", "-")
        .replace(".", "")
        .replace(":", "")
        .replace("(", "")
        .replace(")", "")
    )


def apply_perturbation(img, perturbation):
    img = img.convert("RGB")

    if perturbation == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=4.0))

    if perturbation == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(0.4)

    if perturbation == "rotate":
        return img.rotate(15, expand=True, fillcolor=(255, 255, 255))

    if perturbation == "crop":
        w, h = img.size
        frac = 0.10
        cropped = img.crop((
            int(w * frac),
            int(h * frac),
            int(w * (1 - frac)),
            int(h * (1 - frac)),
        ))
        return cropped.resize((w, h))

    return img


def load_samples(dataset):
    if dataset == "mathvista":
        ds = load_dataset("AI4Math/MathVista", split="testmini")
        return [
            x for x in ds
            if x["question_type"] == "multi_choice"
            and x.get("decoded_image", None) is not None
            and x.get("choices", None) is not None
        ]

    if dataset == "scienceqa":
        ds = load_dataset("derek-thomas/ScienceQA", split="test")
        return [
            x for x in ds
            if str(x["topic"]).lower() == "chemistry"
            and x.get("image", None) is not None
        ]

    if dataset == "mmjee":
        ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")
        return [
            x for x in ds
            if x["subject"] == "Chemistry"
            and x["language"] == "English"
            and x["requires_image"] is True
            and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
            and x.get("image", None) is not None
        ]

    raise ValueError(dataset)


def get_image(sample, dataset):
    if dataset == "mathvista":
        return sample["decoded_image"].convert("RGB")
    return sample["image"].convert("RGB")


def get_question(sample, dataset):
    if dataset == "mathvista":
        return sample.get("query", "")
    if dataset == "scienceqa":
        return sample.get("question", "")
    if dataset == "mmjee":
        return str(sample.get("question", sample.get("query", "Question embedded in image")))
    return ""


def get_choices(sample, dataset):
    if dataset in ["mathvista", "scienceqa"]:
        return sample.get("choices", "")
    if dataset == "mmjee":
        return "Options embedded in image"
    return ""


def safe_bool(x):
    return str(x).strip().lower() in ["true", "1", "yes"]


def truncate(text, n=220):
    text = str(text).replace("\n", " ")
    return text[:n] + ("..." if len(text) > n else "")


def resize_for_export(img, max_w=900):
    img = img.copy().convert("RGB")
    if img.width > max_w:
        scale = max_w / img.width
        img = img.resize((max_w, int(img.height * scale)))
    return img


def save_image_with_caption(img, path, caption):
    img = resize_for_export(img)

    caption_h = 150
    canvas = ImageDraw.Image.new("RGB", (img.width, img.height + caption_h), "white")
    canvas.paste(img, (0, 0))

    draw = ImageDraw.Draw(canvas)
    y = img.height + 10

    words = caption.split()
    line = ""
    lines = []

    for w in words:
        if len(line + " " + w) > 95:
            lines.append(line)
            line = w
        else:
            line += " " + w if line else w

    if line:
        lines.append(line)

    for line in lines[:7]:
        draw.text((10, y), line, fill="black")
        y += 20

    canvas.save(path)


def save_side_by_side(clean_img, pert_img, path, caption, clean_label="Clean", pert_label="Perturbed"):
    clean_img = resize_for_export(clean_img, max_w=650)
    pert_img = resize_for_export(pert_img, max_w=650)

    h = max(clean_img.height, pert_img.height)
    w = clean_img.width + pert_img.width + 30
    label_h = 35
    caption_h = 150

    canvas = ImageDraw.Image.new("RGB", (w, h + label_h + caption_h), "white")
    draw = ImageDraw.Draw(canvas)

    draw.text((10, 8), clean_label, fill="black")
    draw.text((clean_img.width + 30, 8), pert_label, fill="black")

    canvas.paste(clean_img, (0, label_h))
    canvas.paste(pert_img, (clean_img.width + 30, label_h))

    y = h + label_h + 10
    words = caption.split()
    line = ""
    lines = []

    for word in words:
        if len(line + " " + word) > 125:
            lines.append(line)
            line = word
        else:
            line += " " + word if line else word

    if line:
        lines.append(line)

    for line in lines[:7]:
        draw.text((10, y), line, fill="black")
        y += 20

    canvas.save(path)


def add_candidate(rows, dataset, model, kind, idx, row, sample, extra=None):
    img = get_image(sample, dataset)

    gt = row.get("ground_truth", "")
    pred = row.get("prediction", "")
    correct = row.get("correct", "")

    fname = f"{dataset}_{safe_name(model)}_{safe_name(kind)}_idx{idx}.png"
    img_path = IMG_DIR / fname

    q = get_question(sample, dataset)
    choices = get_choices(sample, dataset)

    caption = (
        f"{dataset} | {model} | {kind} | idx={idx} | "
        f"GT={gt} | Pred={pred} | Correct={correct} | "
        f"Q: {truncate(q, 160)}"
    )

    save_image_with_caption(img, img_path, caption)

    rows.append({
        "dataset": dataset,
        "model": model,
        "candidate_type": kind,
        "idx": idx,
        "image_path": str(img_path),
        "clean_image_path": "",
        "perturbed_image_path": "",
        "ground_truth": gt,
        "prediction": pred,
        "correct": correct,
        "question": truncate(q, 500),
        "choices": truncate(choices, 500),
        "metadata": truncate(sample.get("metadata", ""), 500),
        "extra": extra or "",
    })


def add_perturbation_candidate(rows, dataset, model, pert, idx, row, sample):
    clean_img = get_image(sample, dataset)
    pert_img = apply_perturbation(clean_img, pert)

    base = f"{dataset}_{safe_name(model)}_perturbation_flip_{pert}_idx{idx}"

    clean_path = IMG_DIR / f"{base}_clean.png"
    pert_path = IMG_DIR / f"{base}_{pert}.png"
    side_path = IMG_DIR / f"{base}_side_by_side.png"

    q = get_question(sample, dataset)
    choices = get_choices(sample, dataset)

    gt = row.get("ground_truth_clean", "")
    clean_pred = row.get("prediction_clean", "")
    pert_pred = row.get(f"prediction_{pert}", "")

    clean_img.save(clean_path)
    pert_img.save(pert_path)

    caption = (
        f"{dataset} | {model} | clean→{pert} flip | idx={idx} | "
        f"GT={gt} | Clean Pred={clean_pred} correct | "
        f"{pert} Pred={pert_pred} incorrect | Q: {truncate(q, 160)}"
    )

    save_side_by_side(
        clean_img,
        pert_img,
        side_path,
        caption,
        clean_label="Clean",
        pert_label=pert.replace("_", " ").title(),
    )

    rows.append({
        "dataset": dataset,
        "model": model,
        "candidate_type": f"perturbation_flip_{pert}",
        "idx": idx,
        "image_path": str(side_path),
        "clean_image_path": str(clean_path),
        "perturbed_image_path": str(pert_path),
        "ground_truth": gt,
        "prediction": f"clean={clean_pred}; {pert}={pert_pred}",
        "correct": f"clean=True; {pert}=False",
        "question": truncate(q, 500),
        "choices": truncate(choices, 500),
        "metadata": truncate(sample.get("metadata", ""), 500),
        "extra": f"Clean correct but {pert} incorrect",
    })


def extract_success_failure(rows):
    for dataset, cfg in DATASETS.items():
        print(f"Loading samples for {dataset}...")
        samples = load_samples(dataset)

        for model, csv_path in cfg["csvs"].items():
            p = Path(csv_path)
            if not p.exists():
                print(f"Missing: {p}")
                continue

            df = pd.read_csv(p)
            df["correct_bool"] = df["correct"].apply(safe_bool)

            success = df[df["correct_bool"] == True].head(3)
            failure = df[df["correct_bool"] == False].head(3)

            for _, r in success.iterrows():
                idx = int(r["idx"]) if "idx" in r else int(r.name)
                if idx < len(samples):
                    add_candidate(rows, dataset, model, "success", idx, r, samples[idx])

            for _, r in failure.iterrows():
                idx = int(r["idx"]) if "idx" in r else int(r.name)
                if idx < len(samples):
                    add_candidate(rows, dataset, model, "failure", idx, r, samples[idx])


def extract_perturbation_cases(rows):
    for dataset, cfg in DATASETS.items():
        print(f"Finding perturbation flips for {dataset}...")
        samples = load_samples(dataset)

        for model, pattern in cfg["robustness"].items():
            clean_path = Path(pattern.format(pert="clean"))
            if not clean_path.exists():
                print(f"Missing clean robustness: {clean_path}")
                continue

            clean = pd.read_csv(clean_path)
            clean["correct_bool"] = clean["correct"].apply(safe_bool)

            for pert in PERTURBATIONS:
                pert_path = Path(pattern.format(pert=pert))
                if not pert_path.exists():
                    print(f"Missing perturbed robustness: {pert_path}")
                    continue

                pdf = pd.read_csv(pert_path)
                pdf["correct_bool"] = pdf["correct"].apply(safe_bool)

                merged = clean.merge(
                    pdf,
                    on="idx",
                    suffixes=("_clean", f"_{pert}")
                )

                flips = merged[
                    (merged["correct_bool_clean"] == True) &
                    (merged[f"correct_bool_{pert}"] == False)
                ].head(3)

                for _, r in flips.iterrows():
                    idx = int(r["idx"])
                    if idx < len(samples):
                        add_perturbation_candidate(rows, dataset, model, pert, idx, r, samples[idx])


def main():
    rows = []

    extract_success_failure(rows)
    extract_perturbation_cases(rows)

    out_csv = OUT_DIR / "qualitative_candidates.csv"

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "dataset",
            "model",
            "candidate_type",
            "idx",
            "image_path",
            "clean_image_path",
            "perturbed_image_path",
            "ground_truth",
            "prediction",
            "correct",
            "question",
            "choices",
            "metadata",
            "extra",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 80)
    print(f"Saved candidates: {out_csv}")
    print(f"Saved images to: {IMG_DIR}")
    print(f"Total candidates: {len(rows)}")
    print("=" * 80)


if __name__ == "__main__":
    main()