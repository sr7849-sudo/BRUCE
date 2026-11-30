#!/bin/bash
#SBATCH --job-name=internvl_missing_scale
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=08:00:00
#SBATCH --array=0-16%1
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_missing_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_missing_%A_%a.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache_scaling_internvl_retry
export HF_DATASETS_CACHE=/scratch/$USER/hf_cache_scaling_internvl_retry/datasets
export TRANSFORMERS_CACHE=/scratch/$USER/hf_cache_scaling_internvl_retry/transformers
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p /scratch/$USER/vlm_chem_eval/logs
mkdir -p /scratch/$USER/vlm_chem_eval/outputs/perturb_scaling

COMBOS=(
"scienceqa clean 0"
"scienceqa blur 1"
"scienceqa blur 2"
"scienceqa blur 3"
"scienceqa blur 4"
"scienceqa rotate 5"
"scienceqa rotate 10"
"scienceqa rotate 15"
"scienceqa contrast 0.9"
"scienceqa contrast 0.7"
"scienceqa contrast 0.5"
"mathvista clean 0"
"mathvista blur 1"
"mathvista blur 2"
"mmjee clean 0"
"mmjee blur 1"
"mmjee blur 2"
)

read DATASET PERT SEV <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"

hostname
nvidia-smi
echo "DATASET=$DATASET PERT=$PERT SEV=$SEV"

python -u /scratch/$USER/vlm_chem_eval/scripts/analysis/run_internvl_perturb_scaling.py \
  --dataset "$DATASET" \
  --perturb_type "$PERT" \
  --severity "$SEV"
