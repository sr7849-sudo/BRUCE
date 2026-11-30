#!/bin/bash
#SBATCH --job-name=molmo_p6
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/molmo_p6_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/molmo_p6_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

hostname
nvidia-smi

python /scratch/$USER/vlm_chem_eval/scripts/run_molmo_p6_official_style.py