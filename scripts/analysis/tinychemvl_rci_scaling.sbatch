#!/bin/bash
#SBATCH --job-name=tinychemvl_rci
#SBATCH --output=/scratch/%u/vlm_chem_eval/logs/tinychemvl_%A_%a.out
#SBATCH --error=/scratch/%u/vlm_chem_eval/logs/tinychemvl_%A_%a.err

#SBATCH --partition=nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00

#SBATCH --array=0-33%2

source ~/.bashrc
conda activate molmo

BASE=/scratch/$USER/vlm_chem_eval

DATASETS=("scienceqa" "mmjee")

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

python $BASE/scripts/analysis/run_tinychemvl_perturb_scaling.py \
  --dataset "$DATASET" \
  --perturb_type "$PERTURB_TYPE" \
  --severity "$SEVERITY" \
  --max_samples -1 \
  --out_dir $BASE/outputs/advanced_metrics/tinychemvl