#!/bin/bash
#SBATCH --job-name=video_fps
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/video_fps_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/video_fps_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
#   # 12 -> 24 fps
#   sbatch scripts/slurm_video_interpolate_fps.sh /path/to/video.mp4 12 24
#
#   # 24 -> 48 fps
#   sbatch scripts/slurm_video_interpolate_fps.sh /path/to/video.mp4 24 48
#
#   # 30 -> 60 fps
#   sbatch scripts/slurm_video_interpolate_fps.sh /path/to/video.mp4 30 60

set -eo pipefail

VIDEO="${1:?video path required}"
FPS_IN="${2:?input fps required}"
FPS_OUT="${3:?output fps required}"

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
OUTPUT_DIR="${PROJECT_DIR}/results/video_interpolations"

# Generate output filename
VIDEO_BASE=$(basename "${VIDEO}" .mp4)
VIDEO_BASE=$(basename "${VIDEO_BASE}" .mov)
OUT_VIDEO="${OUTPUT_DIR}/${VIDEO_BASE}_${FPS_IN}to${FPS_OUT}fps.mp4"

echo "============================================"
echo "Video FPS Interpolation"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Input video: ${VIDEO}"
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

python scripts/video_interpolate_fps.py \
    --video "${VIDEO}" \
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

