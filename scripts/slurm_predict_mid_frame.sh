#!/bin/bash
#SBATCH --job-name=predict_mid
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/predict_mid_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/predict_mid_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
#   sbatch scripts/slurm_predict_mid_frame.sh <frame0_path> <frame2_path> [output_path]
#
# Example:
#   sbatch scripts/slurm_predict_mid_frame.sh \
#     /path/to/im1.png \
#     /path/to/im3.png \
#     results/predictions/mid_frame.png

set -eo pipefail

FRAME0="${1:?frame0 path required}"
FRAME2="${2:?frame2 path required}"
OUTPUT="${3:-results/predictions/mid_frame_${SLURM_JOB_ID}.png}"

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
CONFIG="${PROJECT_DIR}/configs/vimeo90k.yaml"
CHECKPOINTS_DIR="${PROJECT_DIR}/checkpoints"
# Use the latest CFM checkpoint (100 epochs, rev2)
CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best_100_rev2.pth"
# Fallback to older checkpoint if latest doesn't exist
if [ ! -f "${CFM_CKPT}" ]; then
    CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best.pth"
    echo "Warning: Using fallback CFM checkpoint: ${CFM_CKPT}"
fi

echo "============================================"
echo "CFM Middle Frame Prediction"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Frame 0: ${FRAME0}"
echo "Frame 2: ${FRAME2}"
echo "Output: ${OUTPUT}"
echo "============================================"

module purge
module load anaconda3/2024.2

if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

# Check if input files exist
if [ ! -f "${FRAME0}" ]; then
    echo "ERROR: Frame 0 not found: ${FRAME0}" >&2
    exit 1
fi

if [ ! -f "${FRAME2}" ]; then
    echo "ERROR: Frame 2 not found: ${FRAME2}" >&2
    exit 1
fi

# Create output directory
mkdir -p "$(dirname "${OUTPUT}")"

# Run inference
python scripts/infer_vimeo_interpolation.py \
    --config "${CONFIG}" \
    --checkpoint "${CFM_CKPT}" \
    --frame0 "${FRAME0}" \
    --frame2 "${FRAME2}" \
    --out "${OUTPUT}" \
    --device cuda

echo ""
echo "============================================"
echo "Prediction complete!"
echo "Middle frame saved to: ${OUTPUT}"
echo "============================================"

