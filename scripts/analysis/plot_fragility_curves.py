from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CSV = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/perturb_scaling_compact.csv"
)

OUT_DIR = Path(
    "/scratch/sr7849/vlm_chem_eval/outputs/advanced_metrics/figures/fragility_curves"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_SHARED_LEGEND = True

MODEL_COLORS = {
    "GPT-4.1": "#800020",
    "InternVL2.5-8B": "#CA0123",
    "LLaVA-NeXT-Mistral-7B": "#FFC0CB",
    "Qwen2.5-VL-72B-Instruct": "#46024A",
    "Claude Opus 4.7": "#FF4769",
    "ChemVLM-8B": "#7359C2",
    "Gemini 3.5 Flash": "#691dc4"
}

PERTURB_LABELS = {
    "blur": "Gaussian Blur",
    "rotate": "Rotation",
    "contrast": "Low Contrast",
    "crop": "Center Crop",
}

df = pd.read_csv(CSV)

# Remove broken / excluded models
df["model"] = df["model"].replace({
    "anthropic/claude-opus-4": "Claude Opus 4.7",
    "claude_opus47": "Claude Opus 4.7",
})
df = df[df["model"] != "Qwen3.7-Max"]

# Keep only models with colors defined
df = df[df["model"].isin(MODEL_COLORS.keys())]

datasets = sorted(df["dataset"].unique())
perturbs = ["blur", "rotate", "contrast", "crop"]

for dataset in datasets:
    for perturb in perturbs:
        sub = df[
            (df["dataset"] == dataset)
            & (df["perturb_type"] == perturb)
        ].copy()

        if len(sub) == 0:
            continue

        fig, ax = plt.subplots(figsize=(6.2, 3.8))

        for model in sorted(sub["model"].unique()):
            mdf = sub[sub["model"] == model].copy()
            mdf = mdf.sort_values("severity_num")

            ax.plot(
                mdf["severity_num"],
                mdf["accuracy_percent"],
                marker="o",
                linewidth=2.2,
                markersize=6,
                label=model,
                color=MODEL_COLORS[model],
            )

        ax.set_xlabel("Perturbation Severity")
        ax.set_ylabel("Accuracy (%)")

        ax.set_title(
            f"{dataset}: {PERTURB_LABELS[perturb]} Fragility Curve"
        )

        ax.grid(True, linestyle="--", alpha=0.3)

        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

        if not SAVE_SHARED_LEGEND:
            ax.legend(frameon=False)

        plt.tight_layout()

        out = OUT_DIR / f"{dataset}_{perturb}_fragility_curve.png"
        plt.savefig(out, dpi=300)
        plt.close()

        print("Saved:", out)


# Save one shared legend separately
# Save one shared legend separately
if SAVE_SHARED_LEGEND:

    fig_leg, ax_leg = plt.subplots(figsize=(4.2, 2.2))
    fig_leg.patch.set_facecolor("white")

    ax_leg.axis("off")

    handles = []
    labels = []

    for model, color in MODEL_COLORS.items():

        h, = ax_leg.plot(
            [],
            [],
            color=color,
            marker="o",
            linewidth=2.8,
            markersize=7,
        )

        handles.append(h)
        labels.append(model)

    legend = fig_leg.legend(
        handles,
        labels,
        loc="center",
        ncol=1,
        frameon=False,
        fontsize=11,
        handlelength=2.0,
        labelspacing=0.8,
    )

    legend_path = OUT_DIR / "shared_legend.png"

    fig_leg.savefig(
        legend_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        transparent=False,
    )

    plt.close(fig_leg)

    print("Saved shared legend:", legend_path)