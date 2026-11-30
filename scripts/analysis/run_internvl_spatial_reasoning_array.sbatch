#!/bin/bash
#SBATCH --job-name=internvl_spatial_reasoning
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_spatial_reasoning_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_spatial_reasoning_%A_%a.err
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=10:00:00
#SBATCH --array=0-39%2

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate molmo

BASE=/scratch/$USER/vlm_chem_eval
TASKS=$BASE/outputs/spatial_reasoning_diagnostics/spatial_reasoning_tasks_scienceqa_mmjee.csv

# InternVL tasks are rows 41-80 in the CSV body
IDX=$((SLURM_ARRAY_TASK_ID + 40))
ROW=$((IDX + 2))

DATASET=$(awk -F, -v row=$ROW 'NR==row{print $1}' $TASKS)
MODEL=$(awk -F, -v row=$ROW 'NR==row{print $2}' $TASKS)
DIRECTION=$(awk -F, -v row=$ROW 'NR==row{print $3}' $TASKS)
SEVERITY=$(awk -F, -v row=$ROW 'NR==row{print $5}' $TASKS)

echo "DATASET=$DATASET MODEL=$MODEL DIRECTION=$DIRECTION SEVERITY=$SEVERITY"

python $BASE/scripts/analysis/run_internvl_spatial_reasoning_diagnostic.py \
  --dataset "$DATASET" \
  --perturb_type "$DIRECTION" \
  --severity "$SEVERITY" \
  --max_samples -1 \
  --out_dir /scratch/$USER/vlm_chem_eval/outputs/spatial_reasoning_diagnostics