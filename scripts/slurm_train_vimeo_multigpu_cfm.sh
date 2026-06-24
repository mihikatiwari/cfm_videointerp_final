#!/bin/bash
#SBATCH --job-name=otcfm_vimeo_cfm
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/vimeo_cfm_multi_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/vimeo_cfm_multi_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:2
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Usage: sbatch scripts/slurm_train_vimeo_multigpu_cfm.sh [CONFIG_PATH]
# This script trains with true CFM loss (time sampling + velocity loss)

CONFIG_PATH="${1:-configs/vimeo90k.yaml}"
PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
TMP_CONFIG="$(mktemp ${PROJECT_DIR}/tmp_vimeo_cfm_multi_XXXX.yaml)"

echo "============================================"
echo "Vimeo90K Triplet Interpolation with CFM (2x GPUs)"
echo "Job ID: $SLURM_JOB_ID"
echo "Config: $CONFIG_PATH"
echo "Project Dir: $PROJECT_DIR"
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

cd "$PROJECT_DIR"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export MASTER_PORT=$((12000 + RANDOM % 2000))
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="^lo,docker0"

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

# Copy config to temp and leave as-is (already points to subset_10k)
cp "$CONFIG_PATH" "$TMP_CONFIG"

echo "Starting multi-GPU Vimeo90K CFM training..."
torchrun --standalone --nnodes=1 --nproc_per_node=2 --master_port $MASTER_PORT scripts/train_vimeo_interpolation_cfm.py --config $TMP_CONFIG

echo "Done."
