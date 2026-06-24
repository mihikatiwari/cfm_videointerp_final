#!/bin/bash
#SBATCH --job-name=video_interp
#SBATCH --output=/scratch/gpfs/as0714/vimeo_final_project/logs/video_interp_%j.out
#SBATCH --error=/scratch/gpfs/as0714/vimeo_final_project/logs/video_interp_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Usage:
# sbatch scripts/slurm_video_interpolate_2x.sh <video_path> <checkpoint> [out_video] [config] [fps_out] [--resize H W]
# Example:
# sbatch scripts/slurm_video_interpolate_2x.sh \
#   /scratch/gpfs/as0714/vimeo_final_project/2025-12-07\ 18-53-29.mov \
#   checkpoints/vimeo_interp_best.pth \
#   output_2x.mp4 \
#   configs/vimeo90k.yaml \
#   20 \
#   --resize 256 448

set -eo pipefail

VIDEO="${1:?video path required}"
CKPT="${2:?checkpoint required}"
OUT_VIDEO="${3:-output_2x.mp4}"
CONFIG="${4:-configs/vimeo90k.yaml}"
FPS_OUT="${5:-20}"
shift 5 || true
EXTRA_ARGS=("$@")

echo "============================================"
echo "Video Interpolation 2x"
echo "Video: $VIDEO"
echo "Checkpoint: $CKPT"
echo "Config: $CONFIG"
echo "Out video: $OUT_VIDEO"
echo "FPS out: $FPS_OUT"
echo "Extra args: ${EXTRA_ARGS[*]-}"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "============================================"

module purge
module load anaconda3/2024.2

if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

cd /scratch/gpfs/as0714/vimeo_final_project
export PYTHONPATH="$(pwd):$PYTHONPATH"

python scripts/video_interpolate_2x.py \
  --video "$VIDEO" \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --out_video "$OUT_VIDEO" \
  --fps_out "$FPS_OUT" \
  --device cuda \
  "${EXTRA_ARGS[@]}"

echo "Done. Output video: $OUT_VIDEO"




