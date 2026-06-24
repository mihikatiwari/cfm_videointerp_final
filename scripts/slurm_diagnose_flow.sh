#!/bin/bash
#SBATCH --job-name=diagnose_flow
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/diagnose_flow_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/diagnose_flow_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
# sbatch scripts/slurm_diagnose_flow.sh [checkpoint] [output]
# 
# Examples:
# 1. Check flow estimator only (no checkpoint):
#    sbatch scripts/slurm_diagnose_flow.sh
#
# 2. Check trained model flow (with _100 checkpoint):
#    sbatch scripts/slurm_diagnose_flow.sh checkpoints/vimeo_interp_cfm_best_100.pth
#
# 3. Custom output path:
#    sbatch scripts/slurm_diagnose_flow.sh checkpoints/vimeo_interp_cfm_best_100.pth flow_diagnostic_epoch40.png

set -eo pipefail
PS1=${PS1-}

CKPT="${1:-}"
OUTPUT="${2:-flow_diagnostic.png}"
CONFIG="${3:-configs/vimeo90k.yaml}"

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
DATA_ROOT="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat"

echo "============================================"
echo "Flow Quality Diagnostic"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Config: $CONFIG"
echo "Data Root: $DATA_ROOT"
if [ -n "$CKPT" ]; then
    echo "Checkpoint: $CKPT"
else
    echo "Checkpoint: None (estimator only)"
fi
echo "Output: $OUTPUT"
echo "Project Dir: $PROJECT_DIR"
echo "============================================"

module purge
module load anaconda3/2024.2

# Activate env (fail fast if missing)
if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

cd "$PROJECT_DIR"
export PYTHONPATH="$(pwd):$PYTHONPATH"

# Build command
CMD="python scripts/diagnose_flow_quality.py \
  --config $CONFIG \
  --data_root $DATA_ROOT \
  --output $OUTPUT"

# Add checkpoint if provided
if [ -n "$CKPT" ]; then
    CMD="$CMD --checkpoint $CKPT"
fi

echo "Running diagnostic..."
echo "Command: $CMD"
echo ""

# Run the diagnostic
$CMD

echo ""
echo "Diagnostic complete. Check output: $OUTPUT"
if [ -n "$CKPT" ]; then
    echo "Model flow visualization: ${OUTPUT%.png}_model.png"
fi
echo "Estimator flow visualization: ${OUTPUT%.png}_estimator.png"
