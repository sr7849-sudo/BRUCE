import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"
IN_CSV = BASE / "outputs/advanced_metrics/table4_master_summary.csv"
OUT_DIR = BASE / "outputs/advanced_metrics/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / "pareto_robustness_map.png"

df = pd.read_csv(IN_CSV)

MODEL_COLORS = {
    "GPT-4.1": "#800020",
    "InternVL2.5-8B": "#CA0123",
    "LLaVA-NeXT-Mistral-7B": "#FFC0CB",
    "Qwen2.5-VL-72B-Instruct": "#f5a953",
    "Claude Opus 4.7": "#FF4769",
    "ChemVLM-8B": "#8c7a00",
    "Gemini 3.5 Flash": "#691dc4",
}

DATASET_MARKERS = {
    "ScienceQA-Chemistry": "o",
    "MathVista-MCQ": "^",
    "MMJEE-Chemistry-MCQ": "s",
}

fig, ax = plt.subplots(figsize=(8.5, 5.5))

for _, row in df.iterrows():
    ax.scatter(
        row["mean_corrupted_acc"],
        row["mean_RCI"],
        s=95,
        marker=DATASET_MARKERS.get(row["dataset"], "o"),
        color=MODEL_COLORS.get(row["model"], "#555555"),
        edgecolors="black",
        linewidths=0.7,
        alpha=0.9,
    )

ax.set_xlabel("Mean corrupted accuracy (%)", fontsize=12, fontweight="bold")
ax.set_ylabel("Mean RCI ↓", fontsize=12, fontweight="bold")
ax.set_title("Pareto Robustness Map across Datasets", fontsize=14, fontweight="bold")

ax.grid(True, alpha=0.25)
ax.set_xlim(0, 100)
ax.set_ylim(bottom=0)

ax.text(
    0.75, 0.08,
    "Robust region\n(high accuracy, low RCI)",
    transform=ax.transAxes,
    fontsize=9,
    ha="center",
)

ax.text(
    0.18, 0.86,
    "Fragile region\n(low accuracy, high RCI)",
    transform=ax.transAxes,
    fontsize=9,
    ha="center",
)

model_handles = [
    plt.Line2D(
        [0], [0],
        marker="o",
        color="w",
        label=model,
        markerfacecolor=color,
        markeredgecolor="black",
        markersize=8,
    )
    for model, color in MODEL_COLORS.items()
    if model in df["model"].values
]

dataset_handles = [
    plt.Line2D(
        [0], [0],
        marker=marker,
        color="w",
        label=dataset,
        markerfacecolor="gray",
        markeredgecolor="black",
        markersize=8,
    )
    for dataset, marker in DATASET_MARKERS.items()
    if dataset in df["dataset"].values
]

legend1 = ax.legend(
    handles=model_handles,
    title="Model",
    loc="upper right",
    bbox_to_anchor=(1.42, 1.0),
    fontsize=8,
    
    title_fontsize=9,
)

ax.add_artist(legend1)

ax.legend(
    handles=dataset_handles,
    title="Dataset",
    loc="lower right",
    bbox_to_anchor=(1.42, 0.0),
    fontsize=8,
    title_fontsize=9,
)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
plt.close()

print("Saved:", OUT_PNG)