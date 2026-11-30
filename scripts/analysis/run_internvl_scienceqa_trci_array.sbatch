#!/bin/bash
#SBATCH --job-name=internvl_sqa_trci
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_trci_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/internvl_sqa_trci_%A_%a.err
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=10:00:00
#SBATCH --array=0-19%2

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate molmo

BASE=/scratch/$USER/vlm_chem_eval

DATASET="scienceqa"
DIRECTIONS=("topdown" "bottomup" "lefttoright" "righttoleft")
SEVERITIES=("0.0" "0.2" "0.4" "0.6" "0.8")

DIRID=$((SLURM_ARRAY_TASK_ID / 5))
SEVID=$((SLURM_ARRAY_TASK_ID % 5))

DIRECTION=${DIRECTIONS[$DIRID]}
SEVERITY=${SEVERITIES[$SEVID]}

echo "========================================"
echo "DATASET=$DATASET"
echo "DIRECTION=$DIRECTION"
echo "SEVERITY=$SEVERITY"
echo "========================================"

python $BASE/scripts/analysis/run_internvl_spatial_reasoning_diagnostic.py \
  --dataset "$DATASET" \
  --perturb_type "$DIRECTION" \
  --severity "$SEVERITY" \
  --max_samples -1 \
  --out_dir $BASE/outputs/spatial_reasoning_diagnostics