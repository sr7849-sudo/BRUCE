#!/bin/bash
#SBATCH --job-name=internvl_sqa_prompt
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_prompt_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_prompt_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache_fresh
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p /scratch/$USER/vlm_chem_eval/logs
mkdir -p /scratch/$USER/vlm_chem_eval/outputs/prompt_ablation

hostname
nvidia-smi

for PROMPT_ID in \
  p1_direct \
  p2_zero_shot_cot \
  p3_expert_persona \
  p4_rationale_fewshot \
  p5_criteria_scaffold
do
  echo "============================================================"
  echo "Running prompt: $PROMPT_ID"
  echo "============================================================"

  python -u /scratch/$USER/vlm_chem_eval/scripts/analysis/run_internvl_scienceqa_prompt_ablation.py \
    --prompt_id $PROMPT_ID \
    --out_dir /scratch/$USER/vlm_chem_eval/outputs/prompt_ablation
done