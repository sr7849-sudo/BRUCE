from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"

SUMMARY_CSV = BASE / "outputs/advanced_metrics/spatial_traversal/spatial_traversal_summary.csv"
FIG_DIR = BASE / "outputs/advanced_metrics/spatial_traversal/figures/more-axis/fixed-y"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DIRECTIONS = ["topdown", "bottomup", "lefttoright", "righttoleft"]

CLEAN_ACC = {
    ("chemvlm8b", "mmjee"): 15.22,
    ("claude_opus47", "mmjee"): 0.00,
    ("gpt41", "mmjee"): 21.74,
    ("gemini35flash", "mmjee"): 6.52,
    ("internvl", "mmjee"): 21.74,
    ("llava", "mmjee"): 10.87,
    ("qwen25vl72b", "mmjee"): 13.04,

    ("claude_opus47", "mathvista"): 13.15,
    ("gpt41", "mathvista"): 60.19,
    ("gemini35flash", "mathvista"): 32.00,
    ("internvl", "mathvista"): 71.85,
    ("llava", "mathvista"): 32.41,
    ("qwen25vl72b", "mathvista"): 69.63,

    ("chemvlm8b", "scienceqa"): 77.66,
    ("claude_opus47", "scienceqa"): 58.51,
    ("gpt41", "scienceqa"): 85.11,
    ("gemini35flash", "scienceqa"): 58.00,
    ("internvl", "scienceqa"): 85.11,
    ("llava", "scienceqa"): 39.36,
    ("qwen25vl72b", "scienceqa"): 87.23,
}


def plot_traversal_robustness_more_axis(summary: pd.DataFrame):
    # Use only actual traversal crop severities after clean.
    summary = summary[summary["severity"] > 0.0].copy()

    for (model, dataset), g in summary.groupby(["model", "dataset"]):
        clean_acc = CLEAN_ACC.get((model, dataset))

        if clean_acc is None:
            print(f"[SKIP] Missing clean accuracy for {model} on {dataset}")
            continue

        if clean_acc < 20.0:
            print(f"[SKIP] {model} on {dataset}: clean acc {clean_acc:.2f}% < 20%")
            continue

        plt.figure(figsize=(6.5, 3.8))

        for direction in DIRECTIONS:
            gd = g[g["direction"] == direction].sort_values("severity")

            if gd.empty:
                continue

            x_vals = [0.0] + gd["severity"].tolist()
            y_vals = [clean_acc] + gd["accuracy_percent"].tolist()

            plt.plot(
                x_vals,
                y_vals,
                marker="o",
                linewidth=1.8,
                label=direction,
            )

        plt.xlabel("Cumulative crop fraction")
        plt.ylabel("Accuracy (%)")
        plt.title(f"Spatial traversal robustness: {model} on {dataset}")

        plt.xlim(-0.05, 0.85)
        plt.xticks([0.0, 0.2, 0.4, 0.6, 0.8])

        # Fixed y-axis across all figures
        plt.ylim(0, 90)
        plt.yticks(range(0, 101, 10))

        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()

        out = FIG_DIR / f"traversal_robustness_more_axis_{model}_{dataset}.png"
        plt.savefig(out, dpi=300)
        plt.close()

        print("[Saved]", out)


def main():
    summary = pd.read_csv(SUMMARY_CSV)
    plot_traversal_robustness_more_axis(summary)

    print("=" * 80)
    print("Saved more-axis traversal figures to:", FIG_DIR)
    print("=" * 80)


if __name__ == "__main__":
    main()