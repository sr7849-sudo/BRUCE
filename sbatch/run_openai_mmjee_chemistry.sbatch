#!/bin/bash
#SBATCH --job-name=openai_mmjee
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/openai_mmjee_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/openai_mmjee_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0

mkdir -p /scratch/$USER/vlm_chem_eval/logs
mkdir -p /scratch/$USER/vlm_chem_eval/outputs/analysis

hostname

python /scratch/$USER/vlm_chem_eval/scripts/run_openai_mmjee_chemistry.py