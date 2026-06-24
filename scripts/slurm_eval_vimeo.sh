#!/bin/bash
#SBATCH --job-name=vimeo_eval
#SBATCH --output=/scratch/gpfs/as0714/vimeo_final_project/logs/vimeo_eval_%j.out
#SBATCH --error=/scratch/gpfs/as0714/vimeo_final_project/logs/vimeo_eval_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
# sbatch scripts/slurm_eval_vimeo.sh <checkpoint> <config> <root_dir> [output_json] [--amp] [--resize H W] [--max_samples N]

set -eo pipefail

CKPT="${1:?checkpoint required}"
CONFIG="${2:?config required}"
ROOT="${3:?root dir required}"
OUT="${4:-logs/metrics_otcfm.json}"
shift 4 || true
EXTRA_ARGS=("$@")

echo "============================================"
echo "Vimeo90K Evaluation"
echo "Checkpoint: $CKPT"
echo "Config: $CONFIG"
echo "Root: $ROOT"
echo "Out: $OUT"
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

python scripts/eval_vimeo_metrics.py \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --root "$ROOT" \
  --output "$OUT" \
  "${EXTRA_ARGS[@]}"

echo "Eval complete. Metrics written to $OUT"
#!/bin/bash
#SBATCH --job-name=vimeo_eval
#SBATCH --output=/scratch/gpfs/as0714/vimeo_final_project/logs/eval_%j.out
#SBATCH --error=/scratch/gpfs/as0714/vimeo_final_project/logs/eval_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
# sbatch scripts/slurm_eval_vimeo.sh <checkpoint> <config> [list_file] [resize_H] [resize_W]
# Example:
# sbatch scripts/slurm_eval_vimeo.sh \
#   checkpoints/vimeo_interp_best.pth \
#   configs/vimeo90k.yaml \
#   testlist.txt \
#   256 448

set -eo pipefail

CKPT="${1:?checkpoint required}"
CONFIG="${2:?config required}"
LIST_FILE="${3:-testlist.txt}"
RESIZE_H="${4:-}"
RESIZE_W="${5:-}"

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

OUT_CSV="logs/eval_metrics_${SLURM_JOB_ID}.csv"

python scripts/eval_interpolation.py \
  --config "$CONFIG" \
  --checkpoint "$CKPT" \
  --data_root /scratch/gpfs/as0714/vimeo90k/vimeo_triplet/subset_10k_strat \
  --list_file "$LIST_FILE" \
  ${RESIZE_H:+--resize "$RESIZE_H" "$RESIZE_W"} \
  --num_workers 8 \
  --amp \
  --device cuda \
  --out_csv "$OUT_CSV"

echo "Eval complete. Metrics CSV: $OUT_CSV"

