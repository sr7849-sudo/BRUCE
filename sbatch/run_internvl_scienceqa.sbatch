#!/bin/bash
#SBATCH --job-name=internvl_sqa
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0

hostname
nvidia-smi

python /scratch/$USER/vlm_chem_eval/scripts/run_internvl_scienceqa_chemistry.py