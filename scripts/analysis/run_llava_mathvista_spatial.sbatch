#!/bin/bash
#SBATCH --job-name=llava_mathvista_spatial
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/llava_mathvista_spatial_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/llava_mathvista_spatial_%A_%a.err
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-15%2

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate molmo

BASE=/scratch/$USER/vlm_chem_eval
TASKS=$BASE/outputs/spatial_reasoning_diagnostics/spatial_reasoning_tasks_llava_mathvista.csv

ROW=$((SLURM_ARRAY_TASK_ID + 2))

DATASET=$(awk -F, -v row=$ROW 'NR==row {print $1}' $TASKS)
DIRECTION=$(awk -F, -v row=$ROW 'NR==row {print $3}' $TASKS)
SEVERITY=$(awk -F, -v row=$ROW 'NR==row {print $5}' $TASKS)

echo "DATASET=$DATASET DIRECTION=$DIRECTION SEVERITY=$SEVERITY"

python $BASE/scripts/analysis/run_llava_spatial_reasoning_diagnostic.py \
  --dataset "$DATASET" \
  --perturb_type "$DIRECTION" \
  --severity "$SEVERITY" \
  --max_samples -1
