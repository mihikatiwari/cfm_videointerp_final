#!/bin/bash
#SBATCH --job-name=pytoflow_infer
#SBATCH --output=/scratch/gpfs/as0714/vimeo_final_project/logs/pytoflow_infer_%j.out
#SBATCH --error=/scratch/gpfs/as0714/vimeo_final_project/logs/pytoflow_infer_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

set -eo pipefail
PS1=${PS1-}

module purge
module load anaconda3/2024.2
if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

CKPT="${1:?checkpoint (model) required}"
PATHLIST="${2:-data/vimeo_triplet/testlist.txt}"
DATADIR="${3:-data/vimeo_triplet}"
GPU_ID="${4:-0}"

cd /scratch/gpfs/as0714/pytoflow
export PYTHONPATH="$(pwd):$PYTHONPATH"

python evaluate.py \
  --task interp \
  --dataDir "$DATADIR" \
  --pathlist "$PATHLIST" \
  --model "$CKPT" \
  --gpuID "$GPU_ID"

echo "Pytoflow inference complete. Outputs written under ./evaluate relative to /scratch/gpfs/as0714/pytoflow"




