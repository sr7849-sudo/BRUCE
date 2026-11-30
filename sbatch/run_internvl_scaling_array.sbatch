#!/bin/bash
#SBATCH --job-name=internvl_scale
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=08:00:00
#SBATCH --array=0-16%3
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_scale_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_scale_%A_%a.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache_scaling_internvl
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p /scratch/$USER/vlm_chem_eval/logs
mkdir -p /scratch/$USER/vlm_chem_eval/outputs/perturb_scaling

DATASET=${DATASET:-mathvista}

COMBOS=(
"clean 0"
"blur 1"
"blur 2"
"blur 3"
"blur 4"
"rotate 5"
"rotate 10"
"rotate 15"
"rotate 20"
"contrast 0.9"
"contrast 0.7"
"contrast 0.5"
"contrast 0.3"
"crop 0.05"
"crop 0.10"
"crop 0.15"
"crop 0.20"
)

read PERT SEV <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"

hostname
nvidia-smi
echo "DATASET=$DATASET PERT=$PERT SEV=$SEV"

python -u /scratch/$USER/vlm_chem_eval/scripts/analysis/run_internvl_perturb_scaling.py \
  --dataset "$DATASET" \
  --perturb_type "$PERT" \
  --severity "$SEV"