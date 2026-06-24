#!/bin/bash
#SBATCH --job-name=video_interp_double
#SBATCH --output=/scratch/gpfs/as0714/vimeo_final_project/logs/video_interp_double_%j.out
#SBATCH --error=/scratch/gpfs/as0714/vimeo_final_project/logs/video_interp_double_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
# sbatch scripts/slurm_video_interpolate_double_fps.sh <video_path> <checkpoint> [out_video] [config] [--resize H W] [--fps_out X]
# Example (auto 2× input fps):
# sbatch scripts/slurm_video_interpolate_double_fps.sh \
#   /scratch/gpfs/as0714/vimeo_final_project/2025-12-07\ 18-53-29.mov \
#   checkpoints/vimeo_interp_best.pth \
#   output_2x_auto.mp4 \
#   configs/vimeo90k.yaml
# Example (force 40 fps):
# sbatch scripts/slurm_video_interpolate_double_fps.sh \
#   /scratch/gpfs/as0714/vimeo_final_project/2025-12-07\ 18-53-29.mov \
#   checkpoints/vimeo_interp_best.pth \
#   output_40fps.mp4 \
#   configs/vimeo90k.yaml \
#   --fps_out 40

set -eo pipefail

VIDEO="${1:?video path required}"
CKPT="${2:?checkpoint required}"
OUT_VIDEO="${3:-output_2x.mp4}"
CONFIG="${4:-configs/vimeo90k.yaml}"
shift 4 || true
EXTRA_ARGS=("$@")

echo "============================================"
echo "Video Interpolation (auto 2× fps unless --fps_out provided)"
echo "Video: $VIDEO"
echo "Checkpoint: $CKPT"
echo "Config: $CONFIG"
echo "Out video: $OUT_VIDEO"
echo "Extra args: ${EXTRA_ARGS[*]-}"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "============================================"

module purge
module load anaconda3/2024.2
# Try module ffmpeg; ignore failure (many clusters don't have it as a module)
module load ffmpeg >/dev/null 2>&1 || true

if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

# Ensure ffmpeg is available after activating the env
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ERROR: ffmpeg not found in PATH. Install once with:" >&2
    echo "  conda activate topological_ml" >&2
    echo "  conda install -y -c conda-forge ffmpeg" >&2
    exit 1
fi

cd /scratch/gpfs/as0714/vimeo_final_project
export PYTHONPATH="$(pwd):$PYTHONPATH"

python scripts/video_interpolate_double_fps.py \
  --video "$VIDEO" \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --out_video "$OUT_VIDEO" \
  --device cuda \
  "${EXTRA_ARGS[@]}"

echo "Done. Output video: $OUT_VIDEO"

