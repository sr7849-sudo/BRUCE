from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw

# CHANGE THIS to your image path
INPUT_IMAGE = Path("/scratch/sr7849/vlm_chem_eval/outputs/qualitative/images/mmjee_LLaVA-NeXT-Mistral-7B_failure_idx1.png")

OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/figures/perturbation_examples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLUR_RADIUS = 2
ROTATION_DEG = 8
CONTRAST_FACTOR = 0.45
CROP_FRAC = 0.08


def apply_crop(img, frac):
    w, h = img.size
    cropped = img.crop((
        int(w * frac),
        int(h * frac),
        int(w * (1 - frac)),
        int(h * (1 - frac)),
    ))
    return cropped.resize((w, h))


def add_label(img, label):
    label_h = 45
    canvas = Image.new("RGB", (img.width, img.height + label_h), "white")
    canvas.paste(img, (0, label_h))

    draw = ImageDraw.Draw(canvas)
    draw.text((12, 14), label, fill="black")

    return canvas


def resize_for_strip(img, target_h=280):
    scale = target_h / img.height
    return img.resize((int(img.width * scale), target_h))


def make_strip(panels, gap=18):
    h = max(p.height for p in panels)
    w = sum(p.width for p in panels) + gap * (len(panels) - 1)

    canvas = Image.new("RGB", (w, h), "white")

    x = 0
    for p in panels:
        canvas.paste(p, (x, 0))
        x += p.width + gap

    return canvas


img = Image.open(INPUT_IMAGE).convert("RGB")

outputs = {
    "clean": img,
    "blur_r2": img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS)),
    "rotate_8deg": img.rotate(ROTATION_DEG, expand=True, fillcolor=(255, 255, 255)),
    "low_contrast_0p45": ImageEnhance.Contrast(img).enhance(CONTRAST_FACTOR),
    "crop_0p08": apply_crop(img, CROP_FRAC),
}

panels = []

for name, out_img in outputs.items():
    out_path = OUT_DIR / f"{INPUT_IMAGE.stem}_{name}.png"
    out_img.save(out_path)
    print("Saved:", out_path)

    label = name.replace("_", " ")
    panel = resize_for_strip(out_img)
    panels.append(add_label(panel, label))

strip = make_strip(panels)
strip_path = OUT_DIR / f"{INPUT_IMAGE.stem}_perturbation_strip.png"
strip.save(strip_path)

print("=" * 80)
print("Saved strip:", strip_path)
print("=" * 80)