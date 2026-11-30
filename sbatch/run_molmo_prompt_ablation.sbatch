#!/bin/bash
#SBATCH --job-name=molmo_prompts
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/molmo_prompt_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/molmo_prompt_%A_%a.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

PROMPTS=(
"p1_direct"
"p2_zero_shot_cot"
"p3_expert_persona"
"p4_rationale_fewshot"
"p5_criteria_scaffold"
)

PROMPT_ID=${PROMPTS[$SLURM_ARRAY_TASK_ID]}

echo "Running prompt: $PROMPT_ID"
hostname
nvidia-smi

python /scratch/$USER/vlm_chem_eval/scripts/run_molmo_prompt_ablation.py \
    --prompt_id $PROMPT_ID \
    --out_dir /scratch/$USER/vlm_chem_eval/outputs/prompt_ablation \
    --split validation