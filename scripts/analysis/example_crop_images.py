from pathlib import Path
from PIL import Image, ImageDraw

BASE = Path("/scratch/sr7849/vlm_chem_eval")
IMG_DIR = BASE / "outputs/qualitative/images"
OUT_DIR = BASE / "outputs/advanced_metrics/figures/spatial_occlusion_examples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MMJEE_IMAGE = IMG_DIR / "mmjee_LLaVA-NeXT-Mistral-7B_failure_idx1.png"
SCIENCEQA_IMAGE = IMG_DIR / "scienceqa_GPT-41_success_idx5.png"


def add_label(img, label):
    label_h = 38
    canvas = Image.new("RGB", (img.width, img.height + label_h), "white")
    canvas.paste(img, (0, label_h))
    ImageDraw.Draw(canvas).text((8, 10), label, fill="black")
    return canvas


def resize_width_keep_aspect(img, target_w=360):
    w, h = img.size
    scale = target_w / w
    return img.resize((target_w, max(1, int(h * scale))))


def make_strip(clean_img, paths, labels, out_path, target_w=360):
    panels = [add_label(resize_width_keep_aspect(clean_img, target_w), "Clean")]

    for p, label in zip(paths, labels):
        im = Image.open(p).convert("RGB")
        panels.append(add_label(resize_width_keep_aspect(im, target_w), label))

    gap = 14
    W = sum(p.width for p in panels) + gap * (len(panels) - 1)
    H = max(p.height for p in panels)

    strip = Image.new("RGB", (W, H), "white")

    x = 0
    for p in panels:
        strip.paste(p, (x, 0))
        x += p.width + gap

    strip.save(out_path)
    print("[Saved strip]", out_path)


def crop_from_top(img, fraction):
    w, h = img.size
    y0 = int(h * fraction)
    return img.crop((0, y0, w, h))


def crop_from_bottom(img, fraction):
    w, h = img.size
    y1 = int(h * (1.0 - fraction))
    return img.crop((0, 0, w, y1))


def crop_from_left(img, fraction):
    w, h = img.size
    x0 = int(w * fraction)
    return img.crop((x0, 0, w, h))


def crop_from_right(img, fraction):
    w, h = img.size
    x1 = int(w * (1.0 - fraction))
    return img.crop((0, 0, x1, h))


def generate_cumulative_horizontal_crops(image_path, output_dir, dataset_name, example_id, num_parts=5):
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")

    top_paths, top_labels = [], []
    bottom_paths, bottom_labels = [], []

    for k in range(1, num_parts):
        frac = k / num_parts

        top_crop = crop_from_top(img, frac)
        top_path = output_dir / f"{dataset_name}_{example_id}_topdown_crop_{k}of{num_parts}.png"
        top_crop.save(top_path)
        top_paths.append(top_path)
        top_labels.append(f"Top crop {k}/{num_parts}")
        print("[Saved]", top_path)

        bottom_crop = crop_from_bottom(img, frac)
        bottom_path = output_dir / f"{dataset_name}_{example_id}_bottomup_crop_{k}of{num_parts}.png"
        bottom_crop.save(bottom_path)
        bottom_paths.append(bottom_path)
        bottom_labels.append(f"Bottom crop {k}/{num_parts}")
        print("[Saved]", bottom_path)

    make_strip(
        img,
        top_paths,
        top_labels,
        output_dir / f"{dataset_name}_{example_id}_topdown_cumulative_crop_strip.png",
    )

    make_strip(
        img,
        bottom_paths,
        bottom_labels,
        output_dir / f"{dataset_name}_{example_id}_bottomup_cumulative_crop_strip.png",
    )


def generate_cumulative_vertical_crops(image_path, output_dir, dataset_name, example_id, num_parts=5):
    """
    Vertical cumulative crops.

    Left-to-right:
        step1 removes left 1/5
        step2 removes left 2/5
        step3 removes left 3/5
        ...

    Right-to-left:
        step1 removes right 1/5
        step2 removes right 2/5
        step3 removes right 3/5
        ...

    No resizing of cropped images before saving.
    Aspect ratio is preserved.
    """

    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")

    left_paths, left_labels = [], []
    right_paths, right_labels = [], []

    for k in range(1, num_parts):
        frac = k / num_parts

        left_crop = crop_from_left(img, frac)
        left_path = output_dir / f"{dataset_name}_{example_id}_lefttoright_crop_{k}of{num_parts}.png"
        left_crop.save(left_path)
        left_paths.append(left_path)
        left_labels.append(f"Left crop {k}/{num_parts}")
        print("[Saved]", left_path)

        right_crop = crop_from_right(img, frac)
        right_path = output_dir / f"{dataset_name}_{example_id}_righttoleft_crop_{k}of{num_parts}.png"
        right_crop.save(right_path)
        right_paths.append(right_path)
        right_labels.append(f"Right crop {k}/{num_parts}")
        print("[Saved]", right_path)

    make_strip(
        img,
        left_paths,
        left_labels,
        output_dir / f"{dataset_name}_{example_id}_lefttoright_cumulative_crop_strip.png",
    )

    make_strip(
        img,
        right_paths,
        right_labels,
        output_dir / f"{dataset_name}_{example_id}_righttoleft_cumulative_crop_strip.png",
    )


def main():
    # Clear/recreate manually via shell if needed.
    generate_cumulative_horizontal_crops(
        MMJEE_IMAGE,
        OUT_DIR / "mmjee_horizontal",
        "mmjee",
        "llava_failure_idx1",
        num_parts=5,
    )

    generate_cumulative_horizontal_crops(
        SCIENCEQA_IMAGE,
        OUT_DIR / "scienceqa_horizontal",
        "scienceqa",
        "gpt41_success_idx5",
        num_parts=5,
    )

    generate_cumulative_vertical_crops(
        MMJEE_IMAGE,
        OUT_DIR / "mmjee_vertical",
        "mmjee",
        "llava_failure_idx1",
        num_parts=5,
    )

    generate_cumulative_vertical_crops(
        SCIENCEQA_IMAGE,
        OUT_DIR / "scienceqa_vertical",
        "scienceqa",
        "gpt41_success_idx5",
        num_parts=5,
    )


if __name__ == "__main__":
    main()

