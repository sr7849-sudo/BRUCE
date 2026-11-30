#!/bin/bash
#SBATCH --job-name=gpt41_spatial_reasoning
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/gpt41_spatial_reasoning_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/gpt41_spatial_reasoning_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-39%5

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate molmo

BASE=/scratch/$USER/vlm_chem_eval
TASKS=$BASE/outputs/spatial_reasoning_diagnostics/spatial_reasoning_tasks_scienceqa_mmjee.csv

ROW=$((SLURM_ARRAY_TASK_ID + 2))

DATASET=$(awk -F, -v row=$ROW 'NR==row && $2=="gpt41"{print $1}' $TASKS)
DIRECTION=$(awk -F, -v row=$ROW 'NR==row && $2=="gpt41"{print $3}' $TASKS)
SEVERITY=$(awk -F, -v row=$ROW 'NR==row && $2=="gpt41"{print $5}' $TASKS)

echo "DATASET=$DATASET DIRECTION=$DIRECTION SEVERITY=$SEVERITY"

python $BASE/scripts/analysis/run_gpt41_spatial_reasoning_diagnostic.py \
  --dataset "$DATASET" \
  --perturb_type "$DIRECTION" \
  --severity "$SEVERITY" \
  --max_samples -1