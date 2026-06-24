#!/bin/bash
#SBATCH --job-name=pytoflow_train
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/pytoflow_train_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/pytoflow_train_%j.err
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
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

cd /scratch/gpfs/as0714/pytoflow
export PYTHONPATH="$(pwd):$PYTHONPATH"

PYTHONUNBUFFERED=1 python -u train.py \
  --task interp \
  --dataDir data/vimeo_triplet \
  --pathlist data/vimeo_triplet/trainlist.txt \
  --epoch 19 \
  --batch_size 8 \
  --save_dir checkpoints \
  --lr 1e-4

echo "Pytoflow training submitted for 19 epochs. Checkpoints: /scratch/gpfs/as0714/pytoflow/checkpoints"

