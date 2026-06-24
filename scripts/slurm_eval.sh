#!/bin/bash
#SBATCH --job-name=otcfm_eval
#SBATCH --output=/scratch/gpfs/as0714/finalproject/logs/eval_%j.out
#SBATCH --error=/scratch/gpfs/as0714/finalproject/logs/eval_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# OT-CFM Evaluation Script for Princeton Della/Adroit Cluster
# Usage: sbatch scripts/slurm_eval.sh CHECKPOINT_PATH [--save_predictions]

# Parse command line arguments
CHECKPOINT="${1:-checkpoints/latest.pth}"
SAVE_PREDS="${2:-}"

echo "============================================"
echo "OT-CFM Optical Flow Evaluation"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Checkpoint: $CHECKPOINT"
echo "============================================"

# Load required modules
module purge
module load anaconda3/2024.2
# Try CUDA 12.6 (newest stable), fallback to 12.8, then 11.8
if module avail cudatoolkit/12.6 2>/dev/null | grep -q "cudatoolkit/12.6"; then
    module load cudatoolkit/12.6
elif module avail cudatoolkit/12.8 2>/dev/null | grep -q "cudatoolkit/12.8"; then
    module load cudatoolkit/12.8
elif module avail cudatoolkit/11.8 2>/dev/null | grep -q "cudatoolkit/11.8"; then
    module load cudatoolkit/11.8
else
    echo "WARNING: Could not load CUDA toolkit. Using system CUDA if available."
fi

# Activate conda environment
source activate topological_ml

# Create output directories
mkdir -p /scratch/gpfs/as0714/finalproject/logs /scratch/gpfs/as0714/finalproject/results

# Set environment variables and working directory
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Navigate to project root directory (SLURM runs from spool directory)
cd /scratch/gpfs/as0714/finalproject

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# Run evaluation
echo "Starting evaluation..."
if [ -n "$SAVE_PREDS" ]; then
    python scripts/evaluate_ot_cfm.py --checkpoint $CHECKPOINT --save_predictions
else
    python scripts/evaluate_ot_cfm.py --checkpoint $CHECKPOINT
fi

echo ""
echo "============================================"
echo "Evaluation completed at: $(date)"
echo "============================================"

