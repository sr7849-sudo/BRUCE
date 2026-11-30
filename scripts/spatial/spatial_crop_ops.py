from PIL import Image

def cumulative_crop(img: Image.Image, direction: str, k: int, num_parts: int = 5) -> Image.Image:
    """
    Real cumulative crop. No stretching. Aspect ratio preserved.

    topdown: remove top k/num_parts
    bottomup: remove bottom k/num_parts
    lefttoright: remove left k/num_parts
    righttoleft: remove right k/num_parts
    """
    img = img.convert("RGB")
    w, h = img.size
    frac = k / num_parts

    if direction == "topdown":
        y0 = int(h * frac)
        return img.crop((0, y0, w, h))

    if direction == "bottomup":
        y1 = int(h * (1.0 - frac))
        return img.crop((0, 0, w, y1))

    if direction == "lefttoright":
        x0 = int(w * frac)
        return img.crop((x0, 0, w, h))

    if direction == "righttoleft":
        x1 = int(w * (1.0 - frac))
        return img.crop((0, 0, x1, h))

    raise ValueError(f"Unknown direction: {direction}")