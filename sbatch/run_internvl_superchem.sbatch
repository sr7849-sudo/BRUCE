#!/bin/bash
#SBATCH --job-name=internvl_superchem
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_superchem_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_superchem_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p /scratch/$USER/vlm_chem_eval/logs
mkdir -p /scratch/$USER/vlm_chem_eval/outputs/analysis

hostname
nvidia-smi

python /scratch/$USER/vlm_chem_eval/scripts/run_internvl_superchem.py