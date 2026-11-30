#!/bin/bash
#SBATCH --job-name=claude_rci_scaling
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/claude_rci_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/claude_rci_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --array=0-50%5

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

PERTURBS=("clean:0" \
"blur:1" "blur:2" "blur:3" "blur:4" \
"rotate:5" "rotate:10" "rotate:15" "rotate:20" \
"contrast:0.9" "contrast:0.7" "contrast:0.5" "contrast:0.3" \
"crop:0.05" "crop:0.10" "crop:0.15" "crop:0.20")

DID=$((SLURM_ARRAY_TASK_ID / 17))
PID=$((SLURM_ARRAY_TASK_ID % 17))

DATASET=${DATASETS[$DID]}
PAIR=${PERTURBS[$PID]}

PERTURB_TYPE=${PAIR%%:*}
SEVERITY=${PAIR##*:}

echo "===================================="
echo "DATASET=$DATASET"
echo "PERTURB_TYPE=$PERTURB_TYPE"
echo "SEVERITY=$SEVERITY"
echo "===================================="

python $BASE/scripts/analysis/run_claude_perturb_scaling.py \
  --dataset "$DATASET" \
  --perturb_type "$PERTURB_TYPE" \
  --severity "$SEVERITY" \
  --max_samples -1 \
  --out_dir $BASE/outputs/perturb_scaling