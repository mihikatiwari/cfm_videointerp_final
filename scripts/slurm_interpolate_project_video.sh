#!/bin/bash
#SBATCH --job-name=interp_video
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/interp_video_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/interp_video_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Interpolate the project video at different FPS conversions
# Usage: sbatch scripts/slurm_interpolate_project_video.sh [fps_in] [fps_out]
# Examples:
#   sbatch scripts/slurm_interpolate_project_video.sh 12 24
#   sbatch scripts/slurm_interpolate_project_video.sh 24 48
#   sbatch scripts/slurm_interpolate_project_video.sh 30 60

set -eo pipefail

FPS_IN="${1:-12}"
FPS_OUT="${2:-24}"

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
VIDEO_PATH="${PROJECT_DIR}/2025-12-07 18-53-29.mov"
CONFIG="${PROJECT_DIR}/configs/vimeo90k.yaml"
CHECKPOINTS_DIR="${PROJECT_DIR}/checkpoints"
# Use the latest CFM checkpoint (100 epochs, rev2)
CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best_100_rev2.pth"
# Fallback to older checkpoint if latest doesn't exist
if [ ! -f "${CFM_CKPT}" ]; then
    CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best.pth"
    echo "Warning: Using fallback CFM checkpoint: ${CFM_CKPT}"
fi
OUTPUT_DIR="${PROJECT_DIR}/results/video_interpolations"

# Generate output filename
OUT_VIDEO="${OUTPUT_DIR}/2025-12-07_18-53-29_${FPS_IN}to${FPS_OUT}fps.mp4"

echo "============================================"
echo "Video FPS Interpolation - Project Video"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Input video: ${VIDEO_PATH}"
echo "FPS: ${FPS_IN} -> ${FPS_OUT}"
echo "Output: ${OUT_VIDEO}"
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

mkdir -p "${OUTPUT_DIR}"

# Check if video exists
if [ ! -f "${VIDEO_PATH}" ]; then
    echo "ERROR: Video file not found: ${VIDEO_PATH}" >&2
    exit 1
fi

python scripts/video_interpolate_fps.py \
    --video "${VIDEO_PATH}" \
    --config "${CONFIG}" \
    --checkpoint "${CFM_CKPT}" \
    --fps_in "${FPS_IN}" \
    --fps_out "${FPS_OUT}" \
    --out_video "${OUT_VIDEO}" \
    --device cuda

echo ""
echo "============================================"
echo "Video interpolation complete!"
echo "Output saved to: ${OUT_VIDEO}"
echo "============================================"

