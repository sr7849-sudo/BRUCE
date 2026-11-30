from pathlib import Path
import pandas as pd

BASE = Path("/scratch") / Path.home().name / "vlm_chem_eval"
IN = BASE / "outputs/advanced_metrics/spatial_traversal/spatial_traversal_rci.csv"
OUT = BASE / "outputs/advanced_metrics/spatial_traversal/gemini_weight_sensitivity.csv"

df = pd.read_csv(IN)
df = df[df["model"] == "gemini35flash"].copy()

if df.empty:
    raise RuntimeError("No gemini35flash rows found in spatial_traversal_rci.csv")

configs = {
    "equal":          (0.25, 0.25, 0.25, 0.25),
    "submitted_like": (0.40, 0.20, 0.25, 0.15),
    "acc_heavy":      (0.50, 0.20, 0.20, 0.10),
    "entropy_heavy":  (0.20, 0.50, 0.20, 0.10),
    "failure_heavy":  (0.20, 0.20, 0.50, 0.10),
    "no_spatial":     (0.34, 0.33, 0.33, 0.00),
    "acc_only":       (1.00, 0.00, 0.00, 0.00),
    "no_entropy":     (0.45, 0.00, 0.35, 0.20),
    "no_failure":     (0.45, 0.35, 0.00, 0.20),
}

for name, (wa, we, wf, ws) in configs.items():
    df[f"T_RCI_{name}"] = (
        wa * df["D_acc"] +
        we * df["D_ent"] +
        wf * df["D_fail"] +
        ws * df["D_spatial"]
    )

df.to_csv(OUT, index=False)

score_cols = [c for c in df.columns if c.startswith("T_RCI_")]

print("=" * 80)
print("Saved:", OUT)
print("Rows:", len(df))
print("Datasets:", sorted(df["dataset"].unique()))
print("Directions:", sorted(df["direction"].unique()))
print("=" * 80)

print("\nMEAN T-RCI BY CONFIG")
print(df[score_cols].mean().sort_values())

print("\nCORRELATION BETWEEN CONFIGS")
print(df[score_cols].corr().round(3))

print("\nMEAN BY DATASET")
print(df.groupby("dataset")[score_cols].mean().round(4))

print("\nMEAN BY DIRECTION")
print(df.groupby("direction")[score_cols].mean().round(4))

print("\nCOMPONENT STATS")
print(df[["D_acc", "D_ent", "D_fail", "D_spatial"]].describe().round(4))

print("\nNONZERO ENTROPY FRACTION")
print((df["D_ent"] > 0).mean())
