import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


FAILURE_LABELS = {
    "visual_grounding_failure": "Visual Grounding",
    "geometric_reasoning_failure": "Geometry",
    "ocr_or_visual_parsing": "OCR / Parsing",
    "diagram_graph_interpretation": "Diagram / Graph",
    "chemistry_concept_error": "Chemistry Concept",
    "statistical_reasoning_failure": "Statistical",
    "algebraic_reasoning_failure": "Algebraic",
    "logical_reasoning_failure": "Logical",
    "numerical_reasoning": "Numerical",
    "symbolic_reasoning": "Symbolic",
    "distractor_confusion": "Distractor",
    "answer_formatting": "Formatting",
    "hallucination": "Hallucination",
}

PERTURB_LABELS = {
    "blur": "Blur",
    "low_contrast": "Low Contrast",
    "crop": "Crop",
    "rotate": "Rotate",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if args.normalize:
        value_col = "percentage"
        title_suffix = "Percentage"
    else:
        value_col = "count"
        title_suffix = "Count"

    # aggregate over models to show overall induced failure transition
    grouped = (
        df.groupby(["perturbation", "failure_type"])[value_col]
        .sum()
        .reset_index()
    )

    pivot = grouped.pivot_table(
        index="perturbation",
        columns="failure_type",
        values=value_col,
        aggfunc="sum",
        fill_value=0,
    )

    perturb_order = ["blur", "low_contrast", "crop", "rotate"]
    perturb_order = [p for p in perturb_order if p in pivot.index]
    pivot = pivot.loc[perturb_order]

    # keep columns with nonzero mass
    pivot = pivot.loc[:, (pivot.sum(axis=0) > 0)]

    pretty_index = [PERTURB_LABELS.get(x, x) for x in pivot.index]
    pretty_cols = [FAILURE_LABELS.get(x, x.replace("_", " ").title()) for x in pivot.columns]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    im = ax.imshow(pivot.values, cmap="Reds", aspect="auto")

    ax.set_xticks(range(len(pretty_cols)))
    ax.set_xticklabels(pretty_cols, rotation=25, ha="right")

    ax.set_yticks(range(len(pretty_index)))
    ax.set_yticklabels(pretty_index)

    max_val = pivot.values.max()

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):

            val = pivot.values[i, j]

            label = f"{val:.1f}" if args.normalize else f"{int(val)}"

            # white text on darker cells
            text_color = "white" if val > 0.55 * max_val else "black"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title(f"{args.dataset_name}: Failure Transition Matrix ({title_suffix})")
    ax.set_xlabel("Induced Failure Type")
    ax.set_ylabel("Visual Perturbation")

    cbar = fig.colorbar(im)
    cbar.set_label(title_suffix)

    plt.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)

    print(f"Saved: {out}")


if __name__ == "__main__":
    main()