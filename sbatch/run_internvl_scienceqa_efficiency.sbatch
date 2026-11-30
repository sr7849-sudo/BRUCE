#!/bin/bash
#SBATCH --job-name=internvl_sqa_eff
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_eff_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_eff_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache_fresh
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p /scratch/$USER/vlm_chem_eval/logs
mkdir -p /scratch/$USER/vlm_chem_eval/outputs/advanced_metrics

hostname
nvidia-smi

python -u /scratch/$USER/vlm_chem_eval/scripts/analysis/run_internvl_scienceqa_efficiency.py
