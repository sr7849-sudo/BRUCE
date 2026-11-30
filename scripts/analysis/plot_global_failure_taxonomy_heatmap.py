import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import numpy as np

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"
IN_CSV = BASE / "outputs/advanced_metrics/spatial_traversal/spatial_failure_taxonomy_counts.csv"
OUT_DIR = BASE / "outputs/advanced_metrics/spatial_traversal/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / "global_failure_taxonomy_heatmap.png"
OUT_CSV = OUT_DIR / "global_failure_taxonomy_heatmap_values.csv"

df = pd.read_csv(IN_CSV)


def map_failure_domain(f):
    f = str(f).lower()

    if "ocr" in f or "visual" in f or "parsing" in f:
        return "OCR"

    if (
        "spatial" in f
        or "geometry" in f
        or "orientation" in f
        or "chemistry" in f
        or "structure" in f
        or "molecule" in f
        or "bond" in f
        or "reaction" in f
        or "stereochemistry" in f
        or "compound" in f
        or "topology" in f
    ):
        return "Spatial / Structural"

    if "symbolic" in f or "reasoning" in f or "logic" in f or "inference" in f:
        return "Symbolic Reasoning"

    if (
        "crop" in f
        or "missing" in f
        or "context" in f
        or "semantic" in f
        or "hallucination" in f
        or "not visible" in f
        or "hidden" in f
        or "cut off" in f
    ):
        return "Contextual / Semantic"

    return "Other"


df["failure_domain"] = df["failure_type_inferred"].apply(map_failure_domain)

agg = (
    df.groupby(["model_short", "failure_domain"])["count"]
    .sum()
    .reset_index()
)

agg["total_model_failures"] = agg.groupby("model_short")["count"].transform("sum")
agg["failure_percent"] = 100 * agg["count"] / agg["total_model_failures"]

domain_order = [
    "OCR",
    "Spatial / Structural",
    "Symbolic Reasoning",
    "Contextual / Semantic",
    "Other",
]

heat = (
    agg.pivot_table(
        index="model_short",
        columns="failure_domain",
        values="failure_percent",
        fill_value=0,
    )
    .reindex(columns=domain_order, fill_value=0)
)

heat["max_failure_domain_percent"] = heat.max(axis=1)
heat = heat.sort_values("max_failure_domain_percent", ascending=False)
heat = heat.drop(columns=["max_failure_domain_percent"])

heat.to_csv(OUT_CSV)

warm_cmap = LinearSegmentedColormap.from_list(
    "trci_warm",
    [
        (0.00, "#fffefe"),   # near-white
        (0.02, "#fdebed"),   # ultra-light pink

        # stronger orange region
        (0.10, "#f7b267"),
        (0.18, "#f7954a"),
        (0.28, "#ef6c00"),

        # richer pink transition
        (0.40, "#f284b6"),
        (0.55, "#e64980"),

        # magenta / purple
        (0.72, "#c9184a"),
        (0.86, "#9d4edd"),

        # deep purple
        (1.00, "#4a044e"),
    ],
)

fig, ax = plt.subplots(figsize=(10, 5.5))

im = ax.imshow(
    heat.values,
    aspect="auto",
    cmap=warm_cmap,
    norm=PowerNorm(gamma=0.52, vmin=0, vmax=100),
)

ax.set_xticks(np.arange(-0.5, heat.shape[1], 1), minor=True)
ax.set_yticks(np.arange(-0.5, heat.shape[0], 1), minor=True)

ax.grid(
    which="minor",
    color="black",
    linestyle="-",
    linewidth=1.2,
)

ax.tick_params(which="minor", bottom=False, left=False)

ax.set_xticks(range(len(heat.columns)))
ax.set_xticklabels(
    heat.columns,
    rotation=30,
    ha="right",
    fontsize=10,
)

ax.set_yticks(range(len(heat.index)))
ax.set_yticklabels(
    heat.index,
    fontsize=10,
)

ax.set_title(
    "Global Failure Taxonomy under Traversal Crops",
    fontsize=14,
    fontweight="bold",
)

ax.set_xlabel("Failure Domain", fontsize=11, fontweight="bold",)
ax.set_ylabel("Model", fontsize=11, fontweight="bold",)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Failure Share per Model (%)", fontsize=10)
cbar.set_ticks([0, 20, 40, 60, 80, 100])

for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        val = heat.iloc[i, j]
        ax.text(
            j,
            i,
            f"{val:.1f}",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="black" if val < 25 else "white",
        )

for spine in ax.spines.values():
    spine.set_visible(False)

ax.tick_params(axis="both", which="both", length=0)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
plt.close()

print("Saved heatmap:", OUT_PNG)
print("Saved values:", OUT_CSV)