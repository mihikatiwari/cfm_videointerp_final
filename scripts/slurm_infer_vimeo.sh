#!/bin/bash
#SBATCH --job-name=vimeo_infer
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/vimeo_infer_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/vimeo_infer_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
# sbatch scripts/slurm_infer_vimeo.sh <checkpoint> <frame0> <frame2> [out_png] [config]
# If out_png is omitted, the script will name outputs based on scene/clip and timestamp.
# Example (CFM checkpoint):
# sbatch scripts/slurm_infer_vimeo.sh \
#   checkpoints/vimeo_interp_cfm_best.pth \
#   /scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat/00017/0100/im1.png \
#   /scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat/00017/0100/im3.png \
#   viz_out/pred_mid.png \
#   configs/vimeo90k.yaml

# Be permissive with undefined vars to avoid PS1 errors in non-interactive shells
set -eo pipefail
# Some environments propagate `set -u`; guard PS1 to placate conda activate
PS1=${PS1-}

CKPT="${1:?checkpoint required}"
FRAME0="${2:?frame0 (im1) required}"
FRAME2="${3:?frame2 (im3) required}"
OUT_ARG="${4:-}"
CONFIG="${5:-configs/vimeo90k.yaml}"

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"

echo "============================================"
echo "Vimeo90K Inference"
echo "Checkpoint: $CKPT"
echo "Frame0: $FRAME0"
echo "Frame2: $FRAME2"
echo "Out: ${OUT_ARG:-auto-named}"
echo "Config: $CONFIG"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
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

# Derive scene/clip for naming if OUT not provided
scene=$(basename "$(dirname "$(dirname "$FRAME0")")")
clip=$(basename "$(dirname "$FRAME0")")
ts=$(date +%Y%m%d_%H%M%S)
out="${OUT_ARG:-viz_out/${scene}_${clip}_mid_${ts}.png}"
flow_viz="viz_out/${scene}_${clip}_flow_${ts}.png"

mkdir -p "$(dirname "$out")"

python scripts/infer_vimeo_interpolation.py \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --frame0 "$FRAME0" \
  --frame2 "$FRAME2" \
  --out "$out" \
  --flow_viz "$flow_viz" \
  --device cuda

echo "Inference complete. Output: $out"
echo "Flow viz: $flow_viz"

