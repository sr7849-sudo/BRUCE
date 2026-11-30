import pandas as pd
from pathlib import Path

INTERNVL_PATH = "/scratch/sr7849/vlm_chem_eval/outputs/mathvista/internvl_mathvista_testmini_multichoice.csv"
GPT_PATH = "/scratch/sr7849/vlm_chem_eval/outputs/mathvista/openai_gpt41_mathvista_testmini_multichoice.csv"

OUT_DIR = Path("/scratch/sr7849/vlm_chem_eval/outputs/analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

internvl = pd.read_csv(INTERNVL_PATH)
gpt = pd.read_csv(GPT_PATH)

internvl["model"] = "InternVL2.5-8B"
gpt["model"] = "GPT-4.1"

df = pd.concat([internvl, gpt], ignore_index=True)

df["correct"] = (
    df["correct"]
    .astype(str)
    .str.lower()
    .eq("true")
)

# ============================================================
# OVERALL
# ============================================================

overall = (
    df.groupby("model")["correct"]
    .mean()
    .mul(100)
    .reset_index(name="accuracy")
)

print("\nOVERALL")
print(overall)

overall.to_csv(
    OUT_DIR / "mathvista_overall_accuracy.csv",
    index=False
)

# ============================================================
# TASK
# ============================================================

task_summary = (
    df.groupby(["model", "task"])["correct"]
    .mean()
    .mul(100)
    .reset_index(name="accuracy")
    .sort_values(["model", "accuracy"], ascending=[True, False])
)

print("\nTASK SUMMARY")
print(task_summary.head(20))

task_summary.to_csv(
    OUT_DIR / "mathvista_task_accuracy.csv",
    index=False
)

# ============================================================
# CONTEXT
# ============================================================

context_summary = (
    df.groupby(["model", "context"])["correct"]
    .mean()
    .mul(100)
    .reset_index(name="accuracy")
    .sort_values(["model", "accuracy"], ascending=[True, False])
)

print("\nCONTEXT SUMMARY")
print(context_summary.head(20))

context_summary.to_csv(
    OUT_DIR / "mathvista_context_accuracy.csv",
    index=False
)

# ============================================================
# GRADE
# ============================================================

grade_summary = (
    df.groupby(["model", "grade"])["correct"]
    .mean()
    .mul(100)
    .reset_index(name="accuracy")
    .sort_values(["model", "accuracy"], ascending=[True, False])
)

print("\nGRADE SUMMARY")
print(grade_summary)

grade_summary.to_csv(
    OUT_DIR / "mathvista_grade_accuracy.csv",
    index=False
)

# ============================================================
# SKILLS
# ============================================================

skill_rows = []

for _, row in df.iterrows():

    skills = str(row["skills"])

    for s in skills.split(","):

        s = (
            s.replace("[", "")
             .replace("]", "")
             .replace("'", "")
             .strip()
        )

        if len(s) == 0:
            continue

        skill_rows.append({
            "model": row["model"],
            "skill": s,
            "correct": row["correct"]
        })

skill_df = pd.DataFrame(skill_rows)

skill_summary = (
    skill_df.groupby(["model", "skill"])["correct"]
    .mean()
    .mul(100)
    .reset_index(name="accuracy")
    .sort_values(["model", "accuracy"], ascending=[True, False])
)

print("\nSKILL SUMMARY")
print(skill_summary.head(30))

skill_summary.to_csv(
    OUT_DIR / "mathvista_skill_accuracy.csv",
    index=False
)

print("\nSaved summaries to:", OUT_DIR)