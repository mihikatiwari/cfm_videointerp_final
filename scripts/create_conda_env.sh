#!/bin/bash
# Create conda environment with all dependencies
# Run this ONCE on a login node (with internet access)

echo "============================================"
echo "Creating OT-CFM Conda Environment"
echo "============================================"
echo "Run this on a Della LOGIN NODE (not compute node)"
echo ""

# Load modules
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

# Create environment
echo "Creating conda environment: topological_ml"
conda create -n topological_ml python=3.10 -y

# Activate environment
echo "Activating environment..."
source activate topological_ml

# Install PyTorch first (specific CUDA version)
echo "Installing PyTorch with CUDA 12.1..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install conda packages (more reliable on clusters)
echo "Installing conda packages..."
conda install -c conda-forge -y \
    numpy \
    matplotlib \
    tqdm \
    pillow \
    scipy \
    pyyaml \
    h5py \
    einops \
    scikit-image \
    opencv

# Install pip-only packages
echo "Installing pip packages..."
pip install wandb torchmetrics clean-fid

# Verify installation
echo ""
echo "Verifying installation..."
python -c "
import torch
import einops
import numpy as np
import matplotlib
print('✅ PyTorch version:', torch.__version__)
print('✅ CUDA available:', torch.cuda.is_available())
print('✅ Einops imported successfully')
print('✅ NumPy version:', np.__version__)
print('✅ All core packages imported successfully!')
"

echo ""
echo "============================================"
echo "Environment setup complete!"
echo "============================================"
echo ""
echo "To use this environment in SLURM jobs:"
echo "  The scripts automatically activate topological_ml"
echo ""
echo "Submit jobs from your project directory:"
echo "  cd /scratch/gpfs/as0714/finalproject"
echo "  sbatch scripts/slurm_train.sh"
echo "============================================"
