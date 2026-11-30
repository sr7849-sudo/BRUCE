import re
from datasets import load_dataset
from PIL import ImageEnhance, ImageFilter


def perturb_image(img, perturb_type, severity):
    img = img.convert("RGB")

    if perturb_type == "clean":
        return img

    if perturb_type == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(severity)))

    if perturb_type == "rotate":
        return img.rotate(float(severity), expand=True, fillcolor=(255, 255, 255))

    if perturb_type == "contrast":
        return ImageEnhance.Contrast(img).enhance(float(severity))

    if perturb_type == "crop":
        w, h = img.size
        frac = float(severity)
        cropped = img.crop((
            int(w * frac),
            int(h * frac),
            int(w * (1 - frac)),
            int(h * (1 - frac)),
        ))
        return cropped.resize((w, h))

    if perturb_type in ["topdown", "bottomup", "lefttoright", "righttoleft"]:
        w, h = img.size
        frac = float(severity)

    if frac <= 0:
            return img

    if perturb_type == "topdown":
            y0 = int(h * frac)
            return img.crop((0, y0, w, h))

    if perturb_type == "bottomup":
            y1 = int(h * (1.0 - frac))
            return img.crop((0, 0, w, y1))

    if perturb_type == "lefttoright":
            x0 = int(w * frac)
            return img.crop((x0, 0, w, h))

    if perturb_type == "righttoleft":
            x1 = int(w * (1.0 - frac))
            return img.crop((0, 0, x1, h))

    raise ValueError(f"Unknown perturb_type: {perturb_type}")


def severity_tag(perturb_type, severity):
    if perturb_type == "clean":
        return "clean"
    s = str(severity).replace(".", "p")
    return f"{perturb_type}_{s}"
    

def normalize_mmjee_gt(ans):
    return "".join(sorted(set(re.findall(r"[A-J]", str(ans).upper()))))


def parse_mmjee_pred(raw, qtype):
    text = str(raw).upper()
    letters = re.findall(r"\b[A-J]\b", text)

    if not letters:
        letters = [ch for ch in text if ch in "ABCDEFGHIJ"]

    if not letters:
        return "UNKNOWN"

    if qtype == "MCQ-Multiple":
        return "".join(sorted(set(letters)))

    return letters[0]


def parse_single_pred(raw, valid_letters):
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


def get_mathvista_gt(answer, choices):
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
            return chr(65+i)

    for i, choice in enumerate(choices):
        if ans.lower() in str(choice).strip().lower():
            return chr(65+i)

    return ans.upper()


def load_dataset_rows(dataset):
    if dataset == "scienceqa":
        ds = load_dataset("derek-thomas/ScienceQA", split="test")
        rows = []
        for x in ds:
            if str(x["topic"]).lower() == "chemistry" and x.get("image", None) is not None:
                choices = x["choices"]
                rows.append({
                    "image": x["image"],
                    "question": x["question"],
                    "choices": choices,
                    "ground_truth": chr(65 + int(x["answer"])),
                    "valid_letters": [chr(65+i) for i in range(len(choices))],
                    "question_type": "MCQ",
                    "metadata": str({k: x.get(k, "") for k in ["topic", "category", "grade"]}),
                })
        return rows

    if dataset == "mathvista":
        ds = load_dataset("AI4Math/MathVista", split="testmini")
        rows = []
        for x in ds:
            if (
                x["question_type"] == "multi_choice"
                and x.get("decoded_image", None) is not None
                and x.get("choices", None) is not None
            ):
                choices = x["choices"]
                rows.append({
                    "image": x["decoded_image"],
                    "question": x["query"],
                    "choices": choices,
                    "ground_truth": get_mathvista_gt(x["answer"], choices),
                    "valid_letters": [chr(65+i) for i in range(len(choices))],
                    "question_type": x["question_type"],
                    "answer_type": x.get("answer_type", ""),
                    "metadata": str(x.get("metadata", "")),
                })
        return rows

    if dataset == "mmjee":
        ds = load_dataset("ArkaMukherjee/mmJEE-Eval", split="train")
        rows = []
        for x in ds:
            if (
                x["subject"] == "Chemistry"
                and x["language"] == "English"
                and x["requires_image"] is True
                and x["question_type"] in ["MCQ-Single", "MCQ-Multiple"]
                and x.get("image", None) is not None
            ):
                rows.append({
                    "image": x["image"],
                    "question": "Question and options are embedded in the image.",
                    "choices": [],
                    "ground_truth": normalize_mmjee_gt(x["answer"]),
                    "valid_letters": list("ABCDEFGHIJ"),
                    "question_type": x["question_type"],
                    "metadata": str({
                        "subject": x.get("subject", ""),
                        "question_type": x.get("question_type", ""),
                    }),
                })
        return rows

    raise ValueError(f"Unknown dataset: {dataset}")


def make_prompt(dataset, question, choices, qtype=None):
    if dataset == "mmjee":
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

    opts = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])

    return f"""Answer the visual multiple-choice question using the image.

Question:
{question}

Options:
{opts}

Output only the correct option letter.

Answer:"""


def parse_prediction(dataset, raw, valid_letters, qtype=None):
    if dataset == "mmjee":
        return parse_mmjee_pred(raw, qtype)

    return parse_single_pred(raw, valid_letters)