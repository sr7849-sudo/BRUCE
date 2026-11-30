#!/bin/bash
#SBATCH --job-name=gemini_trci
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/gemini_trci_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/gemini_trci_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-59%2

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate molmo

export OPENROUTER_API_KEY=$OPENROUTER_API_KEY

BASE=/scratch/$USER/vlm_chem_eval

DATASETS=("scienceqa" "mathvista" "mmjee")
DIRECTIONS=("topdown" "bottomup" "lefttoright" "righttoleft")
SEVERITIES=("0.0" "0.2" "0.4" "0.6" "0.8")

DID=$((SLURM_ARRAY_TASK_ID / 20))
REM=$((SLURM_ARRAY_TASK_ID % 20))
DIRID=$((REM / 5))
SEVID=$((REM % 5))

DATASET=${DATASETS[$DID]}
DIRECTION=${DIRECTIONS[$DIRID]}
SEVERITY=${SEVERITIES[$SEVID]}

echo "===================================="
echo "DATASET=$DATASET"
echo "DIRECTION=$DIRECTION"
echo "SEVERITY=$SEVERITY"
echo "===================================="

OUTFILE=$BASE/outputs/spatial_reasoning_diagnostics/gemini35flash_${DATASET}_${DIRECTION}_$(echo $SEVERITY | sed 's/\./p/')_reasoning_diagnostic_summary.csv

if [ -f "$OUTFILE" ]; then
    echo "Skipping existing: $OUTFILE"
    exit 0
fi

python $BASE/scripts/analysis/run_gemini_spatial_traversal.py \
  --dataset "$DATASET" \
  --perturb_type "$DIRECTION" \
  --severity "$SEVERITY" \
  --max_samples 50 \
  --out_dir $BASE/outputs/spatial_reasoning_diagnostics