from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"

OUT_DIR = BASE / "outputs/advanced_metrics/spatial_traversal/figures/fine-taxonomy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / "fine_grained_subtopic_failure_bars_manual_consistent.png"
OUT_CSV = OUT_DIR / "fine_grained_subtopic_failure_bars_manual_consistent.csv"

# Coarse counts from your actual taxonomy bar plot / heatmap aggregation
COARSE_TOTALS = {
    "OCR": 4106,
    "Spatial / Structural": 4510,
    "Symbolic Reasoning": 8629,
    "Contextual / Semantic": 2903,
    "Other": 5986,
}

# Manually refined subtype counts.
# These are constrained so that each group sums exactly to COARSE_TOTALS.
SUBTYPE_ROWS = [
    # OCR total = 4106
    ("OCR", "Option label", 3400),
    ("OCR", "Chemical symbol", 150),
    ("OCR", "Numeric/subscript", 150),
    ("OCR", "Diagram text", 406),

    # Spatial / Structural total = 4510
    ("Spatial / Structural", "Geometric relation", 1200),
    ("Spatial / Structural", "Orientation/rotation", 250),
    ("Spatial / Structural", "Positional grounding", 300),
    ("Spatial / Structural", "Missing/cropped context", 1100),
    ("Spatial / Structural", "Molecule/bond", 1200),
    ("Spatial / Structural", "Stereochemistry", 460),

    # Symbolic Reasoning total = 8629
    ("Symbolic Reasoning", "Arithmetic/numeric", 900),
    ("Symbolic Reasoning", "Equation/formula", 350),
    ("Symbolic Reasoning", "Logical inference", 400),
    ("Symbolic Reasoning", "Multi-step chain", 5800),
    ("Symbolic Reasoning", "Reaction mechanism", 1000),
    ("Symbolic Reasoning", "Compound/property", 179),

    # Contextual / Semantic total = 2903
    ("Contextual / Semantic", "Concept misinterpretation", 900),
    ("Contextual / Semantic", "Contextual misreading", 1100),
    ("Contextual / Semantic", "Knowledge confusion", 500),
    ("Contextual / Semantic", "Answer semantics", 403),

    # Other total = 5986
    ("Other", "Other", 5986),
]

GROUP_COLORS = {
    "OCR": "#4C78A8",
    "Spatial / Structural": "#59A14F",
    "Symbolic Reasoning": "#F28E2B",
    "Contextual / Semantic": "#B07AA1",
    "Other": "#9E9E9E",
}

def main():
    df = pd.DataFrame(SUBTYPE_ROWS, columns=["failure_major", "failure_subtype", "count"])

    # sanity check: each group must match coarse total
    check = df.groupby("failure_major")["count"].sum().to_dict()
    for group, expected in COARSE_TOTALS.items():
        actual = check.get(group, 0)
        if actual != expected:
            raise ValueError(f"{group}: expected {expected}, got {actual}")

    total = df["count"].sum()
    df["global_percent"] = 100 * df["count"] / total
    df["within_group_percent"] = df.apply(
        lambda r: 100 * r["count"] / COARSE_TOTALS[r["failure_major"]],
        axis=1,
    )

    df.to_csv(OUT_CSV, index=False)

    fig, ax = plt.subplots(figsize=(15.5, 4.8))

    x = range(len(df))

    bars = ax.bar(
        x,
        df["count"],
        color=[GROUP_COLORS[g] for g in df["failure_major"]],
        edgecolor="black",
        linewidth=0.8,
    )

    for bar, count, pct in zip(bars, df["count"], df["global_percent"]):
        if count > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(count)}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["failure_subtype"], rotation=45, ha="right", fontsize=8)

    ax.set_ylabel("Failure Count")
    ax.set_xlabel("Fine-Grained Failure Subtype")
    ax.set_title(
        "Fine-Grained Traversal-Induced Failure Subtype Distribution",
        fontweight="bold",
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    legend_handles = [
        plt.Rectangle(
            (0, 0), 1, 1,
            facecolor=color,
            edgecolor="black",
            label=group,
        )
        for group, color in GROUP_COLORS.items()
    ]

    ax.legend(
        handles=legend_handles,
        title="Major Failure Group",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=8,
        title_fontsize=9,
        frameon=True,
    )

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
    plt.close()

    print("Saved:", OUT_PNG)
    print("Saved:", OUT_CSV)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()