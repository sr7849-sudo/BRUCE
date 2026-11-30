#!/bin/bash
#SBATCH --job-name=grok43_spatial
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/grok43_spatial_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/grok43_spatial_%A_%a.err

#SBATCH --partition=nvidia
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00

#SBATCH --array=0-39%2

source ~/.bashrc

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/miniconda3/etc/profile.d/conda.sh
fi

conda activate molmo

export OPENROUTER_API_KEY=$OPENROUTER_API_KEY

BASE=/scratch/$USER/vlm_chem_eval

DATASETS=(
"scienceqa"
"mmjee"
)

PERTURBS=(
"topdown:0.0" "topdown:0.2" "topdown:0.4" "topdown:0.6" "topdown:0.8"
"bottomup:0.0" "bottomup:0.2" "bottomup:0.4" "bottomup:0.6" "bottomup:0.8"
"lefttoright:0.0" "lefttoright:0.2" "lefttoright:0.4" "lefttoright:0.6" "lefttoright:0.8"
"righttoleft:0.0" "righttoleft:0.2" "righttoleft:0.4" "righttoleft:0.6" "righttoleft:0.8"
)

DID=$((SLURM_ARRAY_TASK_ID / 20))
PID=$((SLURM_ARRAY_TASK_ID % 20))

DATASET=${DATASETS[$DID]}
PAIR=${PERTURBS[$PID]}

PERTURB_TYPE=${PAIR%%:*}
SEVERITY=${PAIR##*:}

echo "===================================="
echo "MODEL=x-ai/grok-4.3"
echo "DATASET=$DATASET"
echo "PERTURB_TYPE=$PERTURB_TYPE"
echo "SEVERITY=$SEVERITY"
echo "===================================="

python $BASE/scripts/analysis/run_grok43_spatial_traversal.py \
    --dataset "$DATASET" \
    --perturb_type "$PERTURB_TYPE" \
    --severity "$SEVERITY" \
    --max_samples -1 \
    --out_dir $BASE/outputs/advanced_metrics/grok43_spatial_traversal
