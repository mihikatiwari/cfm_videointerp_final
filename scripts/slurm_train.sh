#!/bin/bash
#SBATCH --job-name=otcfm_train
#SBATCH --output=/scratch/gpfs/as0714/finalproject/logs/train_%j.out
#SBATCH --error=/scratch/gpfs/as0714/finalproject/logs/train_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Single GPU OT-CFM Training Script for Princeton Della/Adroit Cluster
# Optimized for faster training with larger batch size and mixed precision
# Usage: sbatch scripts/slurm_train.sh [--config CONFIG_PATH] [--data_dir DATA_DIR]

# Parse command line arguments
CONFIG_PATH="${1:-configs/default.yaml}"
DATA_DIR="${2:-/scratch/gpfs/as0714/FlyingChairs_release}"
TMP_CONFIG="$(mktemp /scratch/gpfs/as0714/finalproject/tmp_config_XXXX.yaml)"

echo "============================================"
echo "OT-CFM Optical Flow Training"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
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

# Activate conda environment (create if doesn't exist)
CONDA_ENV="topological_ml"
if ! conda env list | grep -q "^$CONDA_ENV "; then
    echo "Creating conda environment: $CONDA_ENV"
    conda create -n $CONDA_ENV python=3.10 -y
fi

source activate $CONDA_ENV

# Dependencies should already be installed in the conda environment

# Create output directories
mkdir -p /scratch/gpfs/as0714/finalproject/logs /scratch/gpfs/as0714/finalproject/checkpoints /scratch/gpfs/as0714/finalproject/results

# Set environment variables and working directory
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Navigate to project root directory (SLURM runs from spool directory)
cd /scratch/gpfs/as0714/finalproject
export WANDB_MODE="offline"  # Use offline mode on cluster, sync later

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# Copy config to a temp file so we don't mutate the base config
cp "$CONFIG_PATH" "$TMP_CONFIG"

# Update config with actual data path and a safe batch size for single GPU
python -c "
import yaml
with open('$TMP_CONFIG', 'r') as f:
    config = yaml.safe_load(f)
config['data']['root_dir'] = '$DATA_DIR'
# Cap dataset size for quick tests (set max_samples here)
config['data']['max_samples'] = 200  # ~180 train / 20 val for smoke tests
# Skip heavy file verification once dataset is trusted
config['data']['verify_files'] = False
# Cap batch size to avoid OOM on single GPU
config['data']['batch_size'] = min(config['data'].get('batch_size', 8), 8)
# Use fewer workers to reduce I/O contention on shared storage
config['data']['num_workers'] = 4
# Enable mixed precision for speed
config['compute']['mixed_precision'] = True
with open('$TMP_CONFIG', 'w') as f:
    yaml.dump(config, f, default_flow_style=False)
print('Updated config for optimized training:')
print(f'  Batch size: {config[\"data\"][\"batch_size\"]}')
print(f'  Max samples: {config[\"data\"].get(\"max_samples\")}')
print(f'  Verify files: {config[\"data\"].get(\"verify_files\")}')
print(f'  Num workers: {config[\"data\"][\"num_workers\"]}')
print(f'  Mixed precision: {config[\"compute\"][\"mixed_precision\"]}')
"

# Run training
echo "Starting training..."
python scripts/train_ot_cfm.py --config $TMP_CONFIG

echo ""
echo "============================================"
echo "Training completed at: $(date)"
echo "============================================"

