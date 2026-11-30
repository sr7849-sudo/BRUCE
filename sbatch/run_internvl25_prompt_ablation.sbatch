#!/bin/bash
#SBATCH --job-name=internvl_prompts
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_prompt_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_prompt_%A_%a.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0

PROMPTS=(
"p1_direct"
"p2_zero_shot_cot"
"p3_expert_persona"
"p4_rationale_fewshot"
"p5_criteria_scaffold"
)

PROMPT_ID=${PROMPTS[$SLURM_ARRAY_TASK_ID]}

echo "Running prompt: $PROMPT_ID"

python /scratch/$USER/vlm_chem_eval/scripts/run_internvl25_prompt_ablation.py \
    --prompt_id $PROMPT_ID