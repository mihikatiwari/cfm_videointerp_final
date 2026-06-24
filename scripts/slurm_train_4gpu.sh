#!/bin/bash
#SBATCH --job-name=otcfm_train_4gpu
#SBATCH --output=/scratch/gpfs/as0714/finalproject/logs/train_4gpu_%j.out
#SBATCH --error=/scratch/gpfs/as0714/finalproject/logs/train_4gpu_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=8:00:00
#SBATCH --gres=gpu:4
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Multi-GPU OT-CFM Training Script for Princeton Della/Adroit Cluster
# Uses 4x GPUs for maximum speed (works with A100, H100, etc.)
# Usage: sbatch scripts/slurm_train_4gpu.sh [--config CONFIG_PATH] [--data_dir DATA_DIR]

# Parse command line arguments
CONFIG_PATH="${1:-configs/default.yaml}"
DATA_DIR="${2:-/scratch/gpfs/as0714/FlyingChairs_release}"

echo "============================================"
echo "OT-CFM Multi-GPU Training (4x GPUs)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: 4 GPUs"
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
module load openmpi/4.1.4  # For distributed training

# Activate conda environment
source activate topological_ml

# Dependencies should already be installed in the conda environment

# Create output directories
mkdir -p /scratch/gpfs/as0714/finalproject/logs /scratch/gpfs/as0714/finalproject/checkpoints /scratch/gpfs/as0714/finalproject/results

# Set environment variables and working directory
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export WANDB_MODE="offline"
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export OMP_NUM_THREADS=8

# Navigate to project root directory (SLURM runs from spool directory)
cd /scratch/gpfs/as0714/finalproject

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# Update config with actual data path and multi-GPU settings
python -c "
import yaml
with open('$CONFIG_PATH', 'r') as f:
    config = yaml.safe_load(f)
config['data']['root_dir'] = '$DATA_DIR'
# Optimize batch size: base batch per GPU, then multiply for 4 GPUs
base_batch = max(config['data']['batch_size'], 16)  # At least 16 per GPU
config['data']['batch_size'] = base_batch * 4  # Total batch size across 4 GPUs
# Ensure num_workers matches CPUs (8 per task, 4 tasks = 32 total, but we'll use 8 per GPU)
config['data']['num_workers'] = 8
# Enable mixed precision for speed
config['compute']['mixed_precision'] = True
# Multi-GPU settings
config['compute']['ddp'] = True
config['compute']['world_size'] = 4
with open('$CONFIG_PATH', 'w') as f:
    yaml.dump(config, f, default_flow_style=False)
print('Updated config for 4-GPU training:')
print(f'  Total batch size: {config[\"data\"][\"batch_size\"]} (16 per GPU)')
print(f'  Num workers: {config[\"data\"][\"num_workers\"]}')
print(f'  Mixed precision: {config[\"compute\"][\"mixed_precision\"]}')
print(f'  World size: {config[\"compute\"][\"world_size\"]}')
"

# Launch distributed training
echo "Starting 4-GPU training..."
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_ot_cfm.py --config $CONFIG_PATH

echo ""
echo "============================================"
echo "4-GPU training completed at: $(date)"
echo "============================================"

