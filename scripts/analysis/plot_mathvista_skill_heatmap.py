import argparse
import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()

parser.add_argument("--inputs", nargs="+", required=True)
parser.add_argument("--out", required=True)

args = parser.parse_args()

frames = []

for f in args.inputs:
    frames.append(pd.read_csv(f))

df = pd.concat(frames)

pivot = df.pivot(
    index="skill",
    columns="model",
    values="accuracy_percent"
)

fig, ax = plt.subplots(figsize=(8,5))

im = ax.imshow(
    pivot.values,
    cmap="RdYlGn",
    aspect="auto"
)

ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels(
    pivot.columns,
    rotation=20
)

ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index)

for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        ax.text(
            j,
            i,
            f"{pivot.values[i,j]:.1f}",
            ha="center",
            va="center",
            color="black"
        )

cbar = fig.colorbar(im)
cbar.set_label("Accuracy (%)")

plt.title("MathVista Skill-Level Accuracy")
plt.tight_layout()

plt.savefig(args.out, dpi=300)
print("Saved:", args.out)