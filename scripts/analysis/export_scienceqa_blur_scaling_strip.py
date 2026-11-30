from pathlib import Path

from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFilter


OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/figures/perturbation_examples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pick a visually clear ScienceQA chemistry image.
# You can change this later if you want another example.
TARGET_IDX = 5

BLUR_LEVELS = [0, 1, 2, 3, 4]


def load_scienceqa_chemistry():
    ds = load_dataset("derek-thomas/ScienceQA", split="test")
    chem = [
        x for x in ds
        if str(x["topic"]).lower() == "chemistry"
        and x.get("image", None) is not None
    ]
    return chem


def apply_blur(img, radius):
    img = img.convert("RGB")
    if radius == 0:
        return img
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def resize_same_height(img, target_h=320):
    scale = target_h / img.height
    return img.resize((int(img.width * scale), target_h))


def add_label(img, label):
    label_h = 42
    canvas = Image.new("RGB", (img.width, img.height + label_h), "white")
    canvas.paste(img, (0, label_h))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), label, fill="black")

    return canvas


def make_strip(images, gap=18):
    h = max(img.height for img in images)
    w = sum(img.width for img in images) + gap * (len(images) - 1)

    canvas = Image.new("RGB", (w, h), "white")

    x = 0
    for img in images:
        canvas.paste(img, (x, 0))
        x += img.width + gap

    return canvas


def main():
    chem = load_scienceqa_chemistry()
    sample = chem[TARGET_IDX]

    base_img = sample["image"].convert("RGB")

    panels = []
    for r in BLUR_LEVELS:
        img = apply_blur(base_img, r)
        img = resize_same_height(img, target_h=320)

        label = "Clean" if r == 0 else f"Blur r={r}"
        panels.append(add_label(img, label))

        single_out = OUT_DIR / f"scienceqa_idx{TARGET_IDX}_blur_r{r}.png"
        img.save(single_out)
        print("Saved:", single_out)

    strip = make_strip(panels)

    strip_out = OUT_DIR / f"scienceqa_idx{TARGET_IDX}_blur_scaling_strip.png"
    strip.save(strip_out)

    meta_out = OUT_DIR / f"scienceqa_idx{TARGET_IDX}_metadata.txt"
    with open(meta_out, "w", encoding="utf-8") as f:
        f.write(f"ScienceQA Chemistry local index: {TARGET_IDX}\n")
        f.write(f"Question: {sample.get('question', '')}\n")
        f.write(f"Choices: {sample.get('choices', '')}\n")
        f.write(f"Answer index: {sample.get('answer', '')}\n")
        f.write(f"Topic: {sample.get('topic', '')}\n")

    print("=" * 80)
    print("Saved strip:", strip_out)
    print("Saved metadata:", meta_out)
    print("=" * 80)


if __name__ == "__main__":
    main()