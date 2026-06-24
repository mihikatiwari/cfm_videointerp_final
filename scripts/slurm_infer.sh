#!/bin/bash
#SBATCH --job-name=otcfm_infer
#SBATCH --output=/scratch/gpfs/as0714/finalproject/logs/infer_%j.out
#SBATCH --error=/scratch/gpfs/as0714/finalproject/logs/infer_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
# sbatch scripts/slurm_infer.sh <checkpoint> <frame0> <frame1> [out_dir] [config]

CKPT="${1:?checkpoint path required}"
FRAME0="${2:?frame0 path required}"
FRAME1="${3:?frame1 path required}"
OUT_DIR="${4:-./viz_out}"
CONFIG="${5:-configs/default.yaml}"

echo "============================================"
echo "OT-CFM Inference"
echo "Checkpoint: $CKPT"
echo "Frame0: $FRAME0"
echo "Frame1: $FRAME1"
echo "Out dir: $OUT_DIR"
echo "Config: $CONFIG"
echo "============================================"

module purge
module load anaconda3/2024.2
conda activate topological_ml

cd /scratch/gpfs/as0714/finalproject
export PYTHONPATH="$(pwd):$PYTHONPATH"

mkdir -p "$OUT_DIR"

python scripts/infer_ot_cfm.py \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --frame0 "$FRAME0" \
  --frame1 "$FRAME1" \
  --out_dir "$OUT_DIR"

echo "Inference completed."

