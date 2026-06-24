#!/bin/bash
#SBATCH --job-name=otcfm_test
#SBATCH --output=/scratch/gpfs/as0714/finalproject/logs/test_%j.out
#SBATCH --error=/scratch/gpfs/as0714/finalproject/logs/test_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Quick Test Script - Verify Setup and Run Demo
# Usage: sbatch scripts/slurm_test.sh

echo "============================================"
echo "OT-CFM Quick Test"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Initial working directory: $(pwd)"
echo "Target project directory: /scratch/gpfs/as0714/finalproject"
echo "============================================"

# Basic sanity checks
echo "Testing basic commands..."
echo "Current user: $(whoami)"
echo "Current hostname: $(hostname)"
echo "Testing file operations..."
touch /tmp/slurm_test_$$ && echo "✅ File creation works" || echo "❌ File creation failed"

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

# Activate conda environment
CONDA_ENV="topological_ml"
if ! conda env list | grep -q "^$CONDA_ENV "; then
    echo "Creating conda environment: $CONDA_ENV"
    conda create -n $CONDA_ENV python=3.10 -y
fi

source activate $CONDA_ENV

# Dependencies should already be installed in the conda environment

# Create output directories
mkdir -p /scratch/gpfs/as0714/finalproject/logs

# Set environment variables and working directory
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Navigate to project root directory (SLURM runs from spool directory)
echo "Attempting to navigate to project directory..."
if [ -d "/scratch/gpfs/as0714/finalproject" ]; then
    cd /scratch/gpfs/as0714/finalproject
    echo "Successfully changed to: $(pwd)"
else
    echo "ERROR: Project directory not found: /scratch/gpfs/as0714/finalproject"
    echo "Available directories in /scratch/gpfs/as0714/:"
    ls -la /scratch/gpfs/as0714/ 2>/dev/null || echo "Cannot access /scratch/gpfs/as0714/"
    exit 1
fi

export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Verify we're in the right place
echo "Current directory: $(pwd)"
if [ ! -d "src" ]; then
    echo "ERROR: src directory not found! Wrong working directory."
    echo "Contents of current directory:"
    ls -la
    exit 1
fi
echo "✅ Successfully found project directory and src/ folder"
# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# Quick verification
echo "Testing basic imports..."
python -c "
import torch
import einops
import sys
print('✅ PyTorch version:', torch.__version__)
print('✅ CUDA available:', torch.cuda.is_available())
print('✅ Einops imported successfully')
print('✅ Python path includes src:', 'src' in str(sys.path))
"

# Run demo to verify everything works
echo "Running OT-CFM demo..."
python scripts/demo_ot_cfm.py

# Test dataset loading
echo ""
echo "Testing dataset loading..."
python -c "
import sys
sys.path.insert(0, '.')
from src.data.flying_chairs import FlyingChairsDataset

# Try to find dataset
import os
possible_paths = [
    '/scratch/gpfs/as0714/FlyingChairs_release',
    './data/flying_chairs',
    os.path.expanduser('~/data/flying_chairs'),
]

for path in possible_paths:
    expanded_path = os.path.expandvars(path)
    if os.path.exists(expanded_path):
        print(f'Found dataset at: {expanded_path}')
        try:
            ds = FlyingChairsDataset(expanded_path, split='train')
            print(f'Successfully loaded {len(ds)} training samples')
            if len(ds) > 0:
                sample = ds[0]
                print(f'Sample shapes: frame={sample[\"frame_0\"].shape}, flow={sample[\"flow_gt\"].shape}')
            break
        except Exception as e:
            print(f'Error loading: {e}')
else:
    print('Dataset not found. Please download FlyingChairs.')
"

echo ""
echo "============================================"
echo "Test completed successfully at: $(date)"
echo "Check log files at: /scratch/gpfs/as0714/finalproject/logs/test_${SLURM_JOB_ID}.out"
echo "============================================"

