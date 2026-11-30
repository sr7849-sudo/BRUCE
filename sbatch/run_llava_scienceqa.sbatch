#!/bin/bash
#SBATCH --job-name=llava_sqa
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/llava_sqa_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/llava_sqa_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

hostname
nvidia-smi

python /scratch/$USER/vlm_chem_eval/scripts/run_llava_scienceqa_chemistry.py