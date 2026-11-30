#!/bin/bash
#SBATCH --job-name=internvl_test
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_test_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_test_%j.err
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=02:00:00

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate molmo

BASE=/scratch/$USER/vlm_chem_eval

python $BASE/scripts/analysis/run_internvl_spatial_reasoning_diagnostic.py \
  --dataset mmjee \
  --perturb_type topdown \
  --severity 0.2 \
  --max_samples 3