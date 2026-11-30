import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"

MTA_CSV = BASE / "outputs/advanced_metrics/spatial_traversal/mean_traversal_accuracy_summary.csv"
TRCI_CSV = BASE / "outputs/advanced_metrics/spatial_traversal/spatial_traversal_rci.csv"

OUT_DIR = BASE / "outputs/advanced_metrics/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / "pareto_traversal_robustness_map.png"
OUT_CSV = OUT_DIR / "pareto_traversal_robustness_map_values.csv"

MODEL_LABELS = {
    "gpt41": "GPT-4.1",
    "internvl": "InternVL2.5-8B",
    "llava": "LLaVA-NeXT-Mistral-7B",
    "qwen25vl72b": "Qwen2.5-VL-72B-Instruct",
    "claude_opus47": "Claude Opus 4.7",
    "chemvlm8b": "ChemVLM-8B",
    "gemini35flash": "Gemini 3.5 Flash",
    "grok43": "Grok 4.3",
}

DATASET_LABELS = {
    "scienceqa": "ScienceQA-Chemistry",
    "mathvista": "MathVista-MCQ",
    "mmjee": "MMJEE-Chemistry-MCQ",
}

MODEL_COLORS = {
    "GPT-4.1": "#800020",
    "InternVL2.5-8B": "#CA0123",
    "LLaVA-NeXT-Mistral-7B": "#FFC0CB",
    "Qwen2.5-VL-72B-Instruct": "#f5a953",
    "Claude Opus 4.7": "#FF4769",
    "ChemVLM-8B": "#8c7a00",
    "Gemini 3.5 Flash": "#691dc4",
    "Grok 4.3": "#2E8B57",
}

DATASET_MARKERS = {
    "ScienceQA-Chemistry": "o",
    "MathVista-MCQ": "^",
    "MMJEE-Chemistry-MCQ": "s",
}


def main():
    mta = pd.read_csv(MTA_CSV)
    trci = pd.read_csv(TRCI_CSV)

    # Mean T-RCI across non-clean traversal severities.
    trci = trci[trci["severity"] > 0].copy()

    trci_summary = (
        trci.groupby(["model", "dataset"])
        .agg(
            mean_T_RCI=("T_RCI", "mean"),
            max_T_RCI=("T_RCI", "max"),
        )
        .reset_index()
    )

    df = mta.merge(
        trci_summary,
        on=["model", "dataset"],
        how="inner",
    )

    # Manually add GPT-4.1 MathVista because T-RCI was computed separately
    manual_rows = pd.DataFrame([
        {
            "model": "gpt41",
            "dataset": "mathvista",
            "mean_traversal_accuracy": 59.69,
            "min_traversal_accuracy": 50.93,
            "max_traversal_accuracy": 69.07,
            "num_conditions": 16,
            "mean_T_RCI": 0.194,
            "max_T_RCI": 0.304,
        }
    ])

    df = pd.concat([df, manual_rows], ignore_index=True)
    df = df.drop_duplicates(subset=["model", "dataset"], keep="last")

    df["model_label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    df["dataset_label"] = df["dataset"].map(DATASET_LABELS).fillna(df["dataset"])

    df.to_csv(OUT_CSV, index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for _, row in df.iterrows():
        ax.scatter(
            row["mean_traversal_accuracy"],
            row["mean_T_RCI"],
            s=95,
            marker=DATASET_MARKERS.get(row["dataset_label"], "o"),
            color=MODEL_COLORS.get(row["model_label"], "#555555"),
            edgecolors="black",
            linewidths=0.7,
            alpha=0.9,
        )

    ax.set_xlabel("Mean traversal accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean T-RCI ↓", fontsize=12, fontweight="bold")
    ax.set_title("Pareto Traversal Robustness Map across Datasets", fontsize=14, fontweight="bold")

    ax.grid(True, alpha=0.25)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)

    ax.text(
        0.75, 0.08,
        "Spatially robust region\n(high traversal accuracy, low T-RCI)",
        transform=ax.transAxes,
        fontsize=9,
        ha="center",
    )

    ax.text(
        0.20, 0.86,
        "Spatially fragile region\n(low traversal accuracy, high T-RCI)",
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
        if model in df["model_label"].values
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
        if dataset in df["dataset_label"].values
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
    print("Saved values:", OUT_CSV)


if __name__ == "__main__":
    main()