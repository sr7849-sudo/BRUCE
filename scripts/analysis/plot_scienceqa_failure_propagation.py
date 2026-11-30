from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/scienceqa_robustness_flip_taxonomy_summary.csv"
)

OUT = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/figures/scienceqa_failure_propagation_stacked.png"
)

PERTURB_ORDER = ["Blur", "Low Contrast", "Crop", "Rotate"]

FAILURE_COLORS = {
    "ocr_or_visual_parsing": "#800020",
    "visual_grounding_failure": "#CA0123",
    "diagram_graph_interpretation": "#FFC0CB",
    "chemistry_concept_error": "#FFB6C1",
    "symbolic_reasoning": "#B22222",
    "numerical_reasoning": "#CD5C5C",
    "distractor_confusion": "#DB7093",
    "answer_formatting": "#FA8072",
    "hallucination": "#E9967A",
}


def pretty_failure(name):
    return (
        name.replace("_", " ")
        .replace("ocr", "OCR")
        .title()
        .replace("Ocr", "OCR")
    )


df = pd.read_csv(CSV)

df["perturbation"] = df["perturbation"].replace({
    "blur": "Blur",
    "crop": "Crop",
    "rotate": "Rotate",
    "low_contrast": "Low Contrast",
})

df["condition"] = df["model"] + "\n" + df["perturbation"]

pivot = df.pivot_table(
    index="condition",
    columns="failure_type",
    values="count",
    aggfunc="sum",
    fill_value=0,
)

condition_order = []
for model in ["GPT-4.1", "InternVL2.5-8B", "LLaVA-NeXT-Mistral-7B"]:
    for pert in PERTURB_ORDER:
        label = model + "\n" + pert
        if label in pivot.index:
            condition_order.append(label)

pivot = pivot.loc[condition_order]

plot_colors = [
    FAILURE_COLORS.get(col, "#CCCCCC")
    for col in pivot.columns
]

ax = pivot.plot(
    kind="bar",
    stacked=True,
    figsize=(9.5, 4.8),
    color=plot_colors,
)

ax.set_ylabel("Clean-correct → perturbed-wrong flips")
ax.set_xlabel("")
ax.set_title("ScienceQA Failure Propagation Under Visual Perturbations")
ax.grid(axis="y", linestyle="--", alpha=0.3)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.xticks(rotation=25, ha="right")

handles, labels = ax.get_legend_handles_labels()
labels = [pretty_failure(x) for x in labels]

ax.legend(
    handles,
    labels,
    title="Induced Failure Type",
    frameon=False,
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
)

plt.tight_layout()

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, dpi=300)

print(f"Saved: {OUT}")