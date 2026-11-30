#!/bin/bash
#SBATCH --job-name=qwen2vl_chem
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/qwen2vl_chem_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/qwen2vl_chem_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache

hostname
nvidia-smi

python /scratch/$USER/vlm_chem_eval/scripts/run_qwen2vl_chem_val.py