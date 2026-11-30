#!/bin/bash
#SBATCH --job-name=internvl_uncert
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_uncert_%j.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_uncert_%j.err

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate molmo

export HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=0

echo "Node: $(hostname)"
nvidia-smi

# --------------------------------------------------
# FIX CORRUPTED INTERNVL CACHE
# --------------------------------------------------

rm -rf /scratch/$USER/hf_cache/models--OpenGVLab--InternVL2_5-8B

# --------------------------------------------------
# PRELOAD TOKENIZER
# --------------------------------------------------

python - <<'PY'
from transformers import AutoTokenizer

MODEL_NAME = "OpenGVLab/InternVL2_5-8B"

tok = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    use_fast=False,
)

print("Tokenizer OK")
PY

# --------------------------------------------------
# RUN UNCERTAINTY ANALYSIS
# --------------------------------------------------

python /scratch/$USER/vlm_chem_eval/scripts/run_internvl_uncertainty.py