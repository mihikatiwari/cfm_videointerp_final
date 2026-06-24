#!/bin/bash
#SBATCH --job-name=otcfm_vimeo_multi
#SBATCH --output=/scratch/gpfs/as0714/vimeo_final_project/logs/vimeo_multi_%j.out
#SBATCH --error=/scratch/gpfs/as0714/vimeo_final_project/logs/vimeo_multi_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:2
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Usage: sbatch scripts/slurm_train_vimeo_multigpu.sh [CONFIG_PATH]

CONFIG_PATH="${1:-configs/vimeo90k.yaml}"
TMP_CONFIG="$(mktemp /scratch/gpfs/as0714/vimeo_final_project/tmp_vimeo_multi_XXXX.yaml)"

echo "============================================"
echo "Vimeo90K Triplet Interpolation (2x GPUs)"
echo "Job ID: $SLURM_JOB_ID"
echo "Config: $CONFIG_PATH"
echo "============================================"

module purge
module load anaconda3/2024.2

# Activate env (fail fast if missing)
if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found. Create it, then retry." >&2
    exit 1
fi

cd /scratch/gpfs/as0714/vimeo_final_project
export PYTHONPATH="$(pwd):$PYTHONPATH"
export MASTER_PORT=$((12000 + RANDOM % 2000))
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="^lo,docker0"

mkdir -p /scratch/gpfs/as0714/vimeo_final_project/logs /scratch/gpfs/as0714/vimeo_final_project/checkpoints

# Copy config to temp and leave as-is (already points to subset_10k)
cp "$CONFIG_PATH" "$TMP_CONFIG"

echo "Starting multi-GPU Vimeo90K training..."
torchrun --standalone --nnodes=1 --nproc_per_node=2 --master_port $MASTER_PORT scripts/train_vimeo_interpolation.py --config $TMP_CONFIG

echo "Done."