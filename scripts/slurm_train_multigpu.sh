#!/bin/bash
#SBATCH --job-name=otcfm_train_multi
#SBATCH --output=/scratch/gpfs/as0714/finalproject/logs/train_multi_%j.out
#SBATCH --error=/scratch/gpfs/as0714/finalproject/logs/train_multi_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:2
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Multi-GPU OT-CFM Training Script for Princeton Della/Adroit Cluster
# Uses 2x GPUs for faster training (works with A100, H100, etc.)
# Usage: sbatch scripts/slurm_train_multigpu.sh [--config CONFIG_PATH] [--data_dir DATA_DIR]

# Parse command line arguments
CONFIG_PATH="${1:-configs/default.yaml}"
DATA_DIR="${2:-/scratch/gpfs/as0714/FlyingChairs_release}"
TMP_CONFIG="$(mktemp /scratch/gpfs/as0714/finalproject/tmp_config_multi_XXXX.yaml)"

echo "============================================"
echo "OT-CFM Multi-GPU Training (2x GPUs)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: 2 GPUs"
echo "Start time: $(date)"
echo "Config: $CONFIG_PATH"
echo "Data directory: $DATA_DIR"
echo "============================================"

# Load required modules
module purge
module load anaconda3/2024.2
# Try CUDA 12.6 (newest stable), fallback to 12.8, then 11.8
if module avail cudatoolkit/12.6 2>/dev/null | grep -q "cudatoolkit/12.6"; then
    module load cudatoolkit/12.6
elif module avail cudatoolkit/12.8 2>/dev/null | grep -q "cudatoolkit/12.8"; then
    module load cudatoolkit/12.8
elif module avail cudatoolkit/11.8 2>/dev/null | grep -q "cudatoolkit/11.8"; then
    module load cudatoolkit/11.8
else
    echo "WARNING: Could not load CUDA toolkit. Using system CUDA if available."
fi
# Load OpenMPI only if available (torchrun --standalone does not require MPI)
if module avail openmpi/4.1.5 2>/dev/null | grep -q "openmpi/4.1.5"; then
    module load openmpi/4.1.5
elif module avail openmpi/4.1.4 2>/dev/null | grep -q "openmpi/4.1.4"; then
    module load openmpi/4.1.4
else
    echo "NOTE: OpenMPI module not loaded (not required for standalone torchrun)."
fi

# Activate conda environment
source activate topological_ml

# Dependencies should already be installed in the conda environment

# Create output directories
mkdir -p /scratch/gpfs/as0714/finalproject/logs /scratch/gpfs/as0714/finalproject/checkpoints /scratch/gpfs/as0714/finalproject/results

# Set environment variables and working directory
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export WANDB_MODE="offline"
export CUDA_VISIBLE_DEVICES="0,1"
export OMP_NUM_THREADS=8
# Avoid master port collisions and common NCCL socket issues
export MASTER_PORT=$((12000 + RANDOM % 2000))
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="^lo,docker0"

# Navigate to project root directory (SLURM runs from spool directory)
cd /scratch/gpfs/as0714/finalproject

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# Copy config to a temp file so we don't mutate the base config
cp "$CONFIG_PATH" "$TMP_CONFIG"

# Update config with actual data path and multi-GPU settings
python -c "
import yaml
with open('$TMP_CONFIG', 'r') as f:
    config = yaml.safe_load(f)
config['data']['root_dir'] = '$DATA_DIR'
# Use full dataset (remove cap if present)
config['data'].pop('max_samples', None)
# Enable verification to rule out bad samples
config['data']['verify_files'] = True
# Nudge LR up a bit to encourage movement
config['training']['lr'] = 3e-6
# Reduce per-GPU batch to 3 for stability (total 6)
per_gpu_batch = 3
config['data']['batch_size'] = per_gpu_batch * 2  # Total batch size across 2 GPUs
# Lighter weight decay to reduce regularization drag
config['training']['weight_decay'] = 5e-5
# Use moderate workers
config['data']['num_workers'] = 8
# Disable mixed precision to reduce NaNs
config['compute']['mixed_precision'] = False
# Save every epoch for visibility
config['training']['save_freq'] = 1
# Limit epochs for this run
config['training']['epochs'] = min(config['training'].get('epochs', 100), 10)
# Multi-GPU settings
config['compute']['ddp'] = True
config['compute']['world_size'] = 2
with open('$TMP_CONFIG', 'w') as f:
    yaml.dump(config, f, default_flow_style=False)
print('Updated config for multi-GPU training:')
print(f'  Total batch size: {config[\"data\"][\"batch_size\"]} ({per_gpu_batch} per GPU)')
print(f'  Max samples: {config[\"data\"].get(\"max_samples\")}')
print(f'  Verify files: {config[\"data\"].get(\"verify_files\")}')
print(f'  Learning rate: {config[\"training\"][\"lr\"]}')
print(f'  Num workers: {config[\"data\"][\"num_workers\"]}')
print(f'  Mixed precision: {config[\"compute\"][\"mixed_precision\"]}')
print(f'  Epochs: {config[\"training\"].get(\"epochs\")}')
"

# Launch distributed training
echo "Starting multi-GPU training..."
torchrun --standalone --nnodes=1 --nproc_per_node=2 --master_port $MASTER_PORT scripts/train_ot_cfm.py --config $TMP_CONFIG

echo ""
echo "============================================"
echo "Multi-GPU training completed at: $(date)"
echo "============================================"