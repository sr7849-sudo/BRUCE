import ast
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd


BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"

INPUT_DIRS = [
    BASE / "outputs/spatial_reasoning_diagnostics",
    BASE / "outputs/perturb_scaling",
    BASE / "outputs/advanced_metrics/grok43_spatial_traversal",
]

OUT_DIR = BASE / "outputs/advanced_metrics/spatial_traversal"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DIRECTIONS = ["topdown", "bottomup", "lefttoright", "righttoleft"]
SEVERITIES = ["0p0", "0p2", "0p4", "0p6", "0p8"]
TRCI_CMAP = LinearSegmentedColormap.from_list(
    "trci_dark_bad",
    [
        "#faeadb",  # low / better
        "#f7aa7d",
        "#ef4f3e",
        "#c8144f",
        "#6d1b5f",
        "#05071f",  # high / worse
    ],
)

TAXONOMY_COLORS = [
    "#800020",
    "#CA0123",
    "#FFC0CB",
    "#46024A",
    "#FF4769",
    "#7359C2",
    "#db0284",
    "#58456e",
    "#662a2a",
    "#f7954a",
    "#691dc4",
]


# ------------------------------------------------------------------
# Weight sensitivity configurations
# ------------------------------------------------------------------
WEIGHT_CONFIGS = {
    "equal":         (0.25, 0.25, 0.25, 0.25),
    "acc_heavy":     (0.50, 0.20, 0.20, 0.10),
    "entropy_heavy": (0.20, 0.50, 0.20, 0.10),
    "failure_heavy": (0.20, 0.20, 0.50, 0.10),
    "no_spatial":    (0.34, 0.33, 0.33, 0.00),
}



def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[SKIP] Could not read {path}: {e}")
        return None


def parse_file_info(path):
    name = path.name

    if "_summary" in name:
        return None

    if not name.endswith(".csv"):
        return None

    # gpt41_mmjee_topdown_0p2_reasoning_diagnostic.csv
    # internvl_mmjee_topdown_0p2.csv
    m = re.match(
        r"(?P<model>gpt41|internvl|llava|qwen3p7max|qwen25vl72b|claude_opus47|gemini35flash|chemvlm8b|grok43)_(?P<dataset>scienceqa|mmjee|mathvista)_(?P<direction>topdown|bottomup|lefttoright|righttoleft)_(?P<severity>0p\d+)(?:_reasoning_diagnostic)?\.csv",
        name,
    )

    if not m:
        return None

    return m.groupdict()


def severity_to_float(s):
    return float(s.replace("p", "."))


def shannon_entropy(values):
    values = [str(v) for v in values if str(v) not in ["nan", "", "UNKNOWN"]]
    if not values:
        return 0.0

    counts = pd.Series(values).value_counts()
    probs = counts / counts.sum()
    return float(-(probs * probs.apply(lambda p: math.log2(p))).sum())


def normalized_entropy(values):
    values = [str(v) for v in values if str(v) not in ["nan", "", "UNKNOWN"]]
    if not values:
        return 0.0

    unique = len(set(values))
    if unique <= 1:
        return 0.0

    return shannon_entropy(values) / math.log2(unique)


def infer_failure_type(row):
    if "failure_type" in row and pd.notna(row["failure_type"]) and str(row["failure_type"]).strip():
        return str(row["failure_type"]).strip()

    text = " ".join(
        str(row.get(c, ""))
        for c in ["failure_explanation", "raw_output", "reasoning"]
        if c in row
    ).lower()

    if any(k in text for k in ["ocr", "read", "text", "label", "symbol", "subscript", "option"]):
        return "ocr_or_visual_parsing"

    if any(k in text for k in ["crop", "missing", "removed", "not visible", "hidden", "cut off"]):
        return "missing_context_due_to_crop"

    if any(k in text for k in ["geometry", "angle", "spatial", "orientation", "rotate", "position"]):
        return "geometric_or_spatial_failure"

    if any(k in text for k in ["molecule", "bond", "reaction", "structure", "stereochemistry", "compound"]):
        return "chemistry_structure_failure"

    if any(k in text for k in ["reasoning", "logic", "inference", "therefore"]):
        return "symbolic_reasoning_failure"

    return "other"


def collect_outputs():
    records = []

    for d in INPUT_DIRS:
        if not d.exists():
            continue

        for path in d.glob("*.csv"):
            info = parse_file_info(path)
            if info is None:
                continue

            df = safe_read_csv(path)
            if df is None or df.empty:
                continue

            df["source_file"] = str(path)
            df["model_short"] = info["model"]
            df["dataset"] = info["dataset"]
            df["direction"] = info["direction"]
            df["severity_tag"] = info["severity"]
            df["severity"] = severity_to_float(info["severity"])

            records.append(df)

    if not records:
        raise RuntimeError("No traversal CSV files found.")

    all_df = pd.concat(records, ignore_index=True)

    if "correct" in all_df.columns:
        all_df["correct_bool"] = all_df["correct"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        raise RuntimeError("No 'correct' column found in traversal files.")

    all_df["failure_type_inferred"] = all_df.apply(
        lambda r: "correct" if r["correct_bool"] else infer_failure_type(r),
        axis=1,
    )

    return all_df


def summarize(all_df):
    rows = []

    group_cols = ["model_short", "dataset", "direction", "severity"]

    for keys, g in all_df.groupby(group_cols):
        model, dataset, direction, severity = keys

        acc = float(g["correct_bool"].mean())
        num = int(len(g))
        correct = int(g["correct_bool"].sum())

        pred_entropy = normalized_entropy(g["prediction"]) if "prediction" in g.columns else 0.0
        raw_pred_entropy = shannon_entropy(g["prediction"]) if "prediction" in g.columns else 0.0

        rows.append({
            "model": model,
            "dataset": dataset,
            "direction": direction,
            "severity": severity,
            "num_samples": num,
            "correct": correct,
            "accuracy": acc,
            "accuracy_percent": acc * 100,
            "prediction_entropy_norm": pred_entropy,
            "prediction_entropy_raw": raw_pred_entropy,
        })

    summary = pd.DataFrame(rows).sort_values(["model", "dataset", "direction", "severity"])
    summary.to_csv(OUT_DIR / "spatial_traversal_summary.csv", index=False)
    return summary


def compute_entropy_collapse(summary):
    rows = []

    for (model, dataset, direction), g in summary.groupby(["model", "dataset", "direction"]):
        clean = g[g["severity"] == 0.0]

        if clean.empty:
            continue

        clean_ent = float(clean["prediction_entropy_norm"].iloc[0])

        for _, r in g.iterrows():
            ent = float(r["prediction_entropy_norm"])
            if clean_ent > 0:
                collapse = max(0.0, (clean_ent - ent) / clean_ent)
            else:
                collapse = 0.0

            rows.append({
                "model": model,
                "dataset": dataset,
                "direction": direction,
                "severity": r["severity"],
                "clean_entropy_norm": clean_ent,
                "entropy_norm": ent,
                "entropy_collapse": collapse,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "spatial_entropy_collapse.csv", index=False)
    return df


def compute_calibration_drift(all_df):
    # Only works if confidence-like columns exist.
    conf_cols = [c for c in all_df.columns if c.lower() in ["confidence", "conf", "prob", "answer_confidence"]]

    rows = []

    if not conf_cols:
        pd.DataFrame([{
            "note": "No confidence column found. Calibration drift cannot be computed from current traversal CSVs."
        }]).to_csv(OUT_DIR / "spatial_calibration_drift.csv", index=False)
        print("[INFO] No confidence column found. Calibration drift skipped.")
        return None

    conf_col = conf_cols[0]
    all_df[conf_col] = pd.to_numeric(all_df[conf_col], errors="coerce")

    for (model, dataset, direction, severity), g in all_df.groupby(["model_short", "dataset", "direction", "severity"]):
        g = g.dropna(subset=[conf_col])
        if g.empty:
            continue

        acc = float(g["correct_bool"].mean())
        avg_conf = float(g[conf_col].mean())
        ece_proxy = abs(avg_conf - acc)

        rows.append({
            "model": model,
            "dataset": dataset,
            "direction": direction,
            "severity": severity,
            "accuracy": acc,
            "avg_confidence": avg_conf,
            "ece_proxy": ece_proxy,
        })

    df = pd.DataFrame(rows)

    drift_rows = []
    for (model, dataset, direction), g in df.groupby(["model", "dataset", "direction"]):
        clean = g[g["severity"] == 0.0]
        if clean.empty:
            continue
        clean_ece = float(clean["ece_proxy"].iloc[0])

        for _, r in g.iterrows():
            drift_rows.append({
                **r.to_dict(),
                "clean_ece_proxy": clean_ece,
                "calibration_drift": float(r["ece_proxy"] - clean_ece),
            })

    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(OUT_DIR / "spatial_calibration_drift.csv", index=False)
    return drift_df


def failure_taxonomy(all_df):
    wrong = all_df[~all_df["correct_bool"]].copy()

    if wrong.empty:
        out = pd.DataFrame()
        out.to_csv(OUT_DIR / "spatial_failure_taxonomy_counts.csv", index=False)
        return out

    counts = (
        wrong.groupby(["model_short", "dataset", "direction", "severity", "failure_type_inferred"])
        .size()
        .reset_index(name="count")
    )

    totals = (
        wrong.groupby(["model_short", "dataset", "direction", "severity"])
        .size()
        .reset_index(name="total_wrong")
    )

    out = counts.merge(totals, on=["model_short", "dataset", "direction", "severity"])
    out["percentage"] = out["count"] / out["total_wrong"] * 100
    out = out.sort_values(["model_short", "dataset", "direction", "severity", "count"], ascending=[True, True, True, True, False])

    out.to_csv(OUT_DIR / "spatial_failure_taxonomy_counts.csv", index=False)
    return out


def compute_traversal_rci(summary, entropy_df, failure_df):
    # T-RCI = weighted degradation over spatial traversal.
    # D_acc = max(0, clean_acc - acc) / clean_acc
    # D_ent = entropy collapse
    # D_fail = wrong fraction normalized by direction severity condition
    # D_cal optional omitted unless calibration available.
    rows = []

    fail_frac = {}
    if failure_df is not None and not failure_df.empty:
        totals = failure_df.groupby(["model_short", "dataset", "direction", "severity"])["count"].sum().reset_index()
        for _, r in totals.iterrows():
            key = (r["model_short"], r["dataset"], r["direction"], r["severity"])
            fail_frac[key] = r["count"]

    ent_lookup = {}
    if entropy_df is not None and not entropy_df.empty:
        for _, r in entropy_df.iterrows():
            key = (r["model"], r["dataset"], r["direction"], r["severity"])
            ent_lookup[key] = r["entropy_collapse"]

    for (model, dataset, direction), g in summary.groupby(["model", "dataset", "direction"]):
        clean = g[g["severity"] == 0.0]

        if clean.empty:
            continue

        clean_acc = float(clean["accuracy"].iloc[0])

        for _, r in g.iterrows():
            acc = float(r["accuracy"])
            severity = float(r["severity"])

            if clean_acc > 0:
                d_acc = max(0.0, clean_acc - acc) / clean_acc
            else:
                d_acc = 0.0

            key = (model, dataset, direction, severity)
            d_ent = float(ent_lookup.get(key, 0.0))

            # Failure pressure is just error rate at that spatial crop.
            d_fail = 1.0 - acc

            # Spatial severity weighting: higher crop fraction matters more.
            d_spatial = severity

            row = {
                "model": model,
                "dataset": dataset,
                "direction": direction,
                "severity": severity,
                "accuracy": acc,
                "clean_accuracy": clean_acc,
                "D_acc": d_acc,
                "D_ent": d_ent,
                "D_fail": d_fail,
                "D_spatial": d_spatial,
            }

            for name, (wa, we, wf, ws) in WEIGHT_CONFIGS.items():
                row[f"T_RCI_{name}"] = (
                    wa * d_acc +
                    we * d_ent +
                    wf * d_fail +
                    ws * d_spatial
                )

            rows.append(row)

    df = pd.DataFrame(rows).sort_values(["model", "dataset", "direction", "severity"])
    df.to_csv(OUT_DIR / "spatial_traversal_rci_weight_sensitivity.csv", index=False)
    return df


def plot_traversal_robustness(summary):
    for (model, dataset), g in summary.groupby(["model", "dataset"]):
        plt.figure(figsize=(6.5, 3.8))

        for direction in DIRECTIONS:
            gd = g[g["direction"] == direction].sort_values("severity")
            if gd.empty:
                continue
            plt.plot(gd["severity"], gd["accuracy_percent"], marker="o", label=direction)

        plt.xlabel("Cumulative crop fraction")
        plt.ylabel("Accuracy (%)")
        plt.title(f"Spatial traversal robustness: {model} on {dataset}")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()

        out = FIG_DIR / f"traversal_robustness_{model}_{dataset}.png"
        plt.savefig(out, dpi=300)
        plt.close()
        print("[Saved]", out)


def plot_directional_fragility_heatmap(rci_df):
    if rci_df is None or rci_df.empty:
        print("[INFO] No RCI rows found. Heatmaps skipped.")
        return

    # Use non-clean rows only. If only one severity exists, still plot it.
    g = (
        rci_df[rci_df["severity"] > 0]
        .groupby(["model", "dataset", "direction"])["T_RCI"]
        .mean()
        .reset_index()
    )

    if g.empty:
        print("[INFO] No non-clean RCI rows found. Heatmaps skipped.")
        return

    vmin = float(g["T_RCI"].min())
    vmax = float(g["T_RCI"].max())

    for (model, dataset), gd in g.groupby(["model", "dataset"]):
        mat = gd.set_index("direction").reindex(DIRECTIONS)[["T_RCI"]]

        fig, ax = plt.subplots(figsize=(4.4, 3.4))

        im = ax.imshow(
            mat.values,
            aspect="auto",
            cmap=TRCI_CMAP,
            vmin=vmin,
            vmax=vmax,
        )

        ax.set_xticks([0])
        ax.set_xticklabels([dataset])
        ax.set_yticks(range(len(DIRECTIONS)))
        ax.set_yticklabels(DIRECTIONS)

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Mean T-RCI")

        for i, val in enumerate(mat["T_RCI"].values):
            if pd.notna(val):
                norm_val = (val - vmin) / (vmax - vmin + 1e-9)
                text_color = "black" if norm_val < 0.22 else "white"
                ax.text(
                    0,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    fontweight="bold",
                )
            else:
                ax.text(
                    0,
                    i,
                    "NA",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9,
                )

        ax.set_title(f"Directional fragility: {model} on {dataset}")
        plt.tight_layout()

        out = FIG_DIR / f"directional_fragility_heatmap_{model}_{dataset}.png"
        plt.savefig(out, dpi=300)
        plt.close()
        print("[Saved]", out)


def plot_failure_taxonomy(failure_df):
    if failure_df is None or failure_df.empty:
        return

    # Aggregate over severities for readability.
    agg = (
        failure_df.groupby(["model_short", "dataset", "direction", "failure_type_inferred"])["count"]
        .sum()
        .reset_index()
    )

    for (model, dataset), g in agg.groupby(["model_short", "dataset"]):
        pivot = g.pivot_table(
            index="direction",
            columns="failure_type_inferred",
            values="count",
            aggfunc="sum",
            fill_value=0,
        ).reindex(DIRECTIONS)

        plt.figure(figsize=(8, 4))
        bottom = None

        for i, col in enumerate(pivot.columns):
            vals = pivot[col].values
            color = TAXONOMY_COLORS[i % len(TAXONOMY_COLORS)]

            if bottom is None:
                plt.bar(pivot.index, vals, label=col, color=color)
                bottom = vals
            else:
                plt.bar(pivot.index, vals, bottom=bottom, label=col, color=color)
                bottom = bottom + vals

        plt.ylabel("Failure count")
        plt.title(f"Failure taxonomy under traversal crops: {model} on {dataset}")
        plt.xticks(rotation=20)
        plt.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()

        out = FIG_DIR / f"failure_taxonomy_{model}_{dataset}.png"
        plt.savefig(out, dpi=300)
        plt.close()
        print("[Saved]", out)


def main():
    all_df = collect_outputs()
    all_df.to_csv(OUT_DIR / "spatial_traversal_all_rows.csv", index=False)

    summary = summarize(all_df)
    entropy_df = compute_entropy_collapse(summary)
    calibration_df = compute_calibration_drift(all_df)
    failure_df = failure_taxonomy(all_df)
    rci_df = compute_traversal_rci(summary, entropy_df, failure_df)

    plot_traversal_robustness(summary)
    plot_directional_fragility_heatmap(rci_df)
    plot_failure_taxonomy(failure_df)

    print("=" * 80)
    print("Saved outputs to:", OUT_DIR)
    print("Saved figures to:", FIG_DIR)
    print("Rows:", len(all_df))
    print("Summary rows:", len(summary))
    print("RCI rows:", len(rci_df))
    print("=" * 80)


if __name__ == "__main__":
    main()