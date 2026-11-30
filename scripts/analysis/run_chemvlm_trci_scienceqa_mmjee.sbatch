#!/bin/bash
#SBATCH --job-name=chemvlm_trci
#SBATCH --output=/scratch/%u/chem_vlm_logs/chemvlm_trci_%A_%a.out
#SBATCH --error=/scratch/%u/chem_vlm_logs/chemvlm_trci_%A_%a.err
#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-39%3

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate chemvlm

mkdir -p /scratch/$USER/chem_vlm_logs

BASE=/scratch/$USER/vlm_chem_eval

DATASETS=("scienceqa" "mmjee")
DIRECTIONS=("topdown" "bottomup" "lefttoright" "righttoleft")
SEVERITIES=("0.0" "0.2" "0.4" "0.6" "0.8")

DID=$((SLURM_ARRAY_TASK_ID / 20))
REM=$((SLURM_ARRAY_TASK_ID % 20))
DIRID=$((REM / 5))
SEVID=$((REM % 5))

DATASET=${DATASETS[$DID]}
DIRECTION=${DIRECTIONS[$DIRID]}
SEVERITY=${SEVERITIES[$SEVID]}

echo "DATASET=$DATASET"
echo "DIRECTION=$DIRECTION"
echo "SEVERITY=$SEVERITY"

python /scratch/sr7849/vlm_chem_eval/scripts/analysis/run_chemvlm_spatial_traversal.py \
  --dataset "$DATASET" \
  --perturb_type "$DIRECTION" \
  --severity "$SEVERITY" \
  --max_samples -1 \
  --out_dir $BASE/outputs/spatial_reasoning_diagnostics