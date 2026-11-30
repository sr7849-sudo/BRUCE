#!/bin/bash
#SBATCH --job-name=llava_robust
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/llava_robust_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/llava_robust_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache_llava_robust
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p $HF_HOME
mkdir -p /scratch/$USER/vlm_chem_eval/logs
mkdir -p /scratch/$USER/vlm_chem_eval/outputs/robustness

hostname
nvidia-smi

for P in clean blur low_contrast crop rotate
do
  echo "======================================================"
  echo "Running perturbation: $P"
  echo "======================================================"

  python -u /scratch/$USER/vlm_chem_eval/scripts/analysis/run_llava_mathvista_robustness.py \
    --perturbation $P
done
