#!/bin/bash
# Setup script for Princeton Della cluster
# Run once to create environment and verify data

echo "============================================"
echo "OT-CFM Setup for Della Cluster"
echo "============================================"
echo "IMPORTANT: Run this on a LOGIN NODE (not compute node)"
echo "Login nodes have internet access for package installation"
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

# Create conda environment
CONDA_ENV="topological_ml"
if conda env list | grep -q "^$CONDA_ENV "; then
    echo "Environment '$CONDA_ENV' already exists. Updating..."
    source activate $CONDA_ENV
else
    echo "Creating environment '$CONDA_ENV'..."
    conda create -n $CONDA_ENV python=3.10 -y
    source activate $CONDA_ENV
fi

# Install PyTorch with CUDA support
echo "Installing PyTorch..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install dependencies using conda (better for cluster environments)
echo "Installing conda packages..."
conda install -c conda-forge -y numpy matplotlib tqdm pillow scipy pyyaml h5py einops scikit-image opencv-python

echo "Installing pip-only packages..."
pip install wandb torchmetrics

# Create directories
mkdir -p /scratch/gpfs/as0714/finalproject/logs /scratch/gpfs/as0714/finalproject/checkpoints /scratch/gpfs/as0714/finalproject/results

# Verify CUDA
echo ""
echo "Verifying CUDA installation..."
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}') if torch.cuda.is_available() else None"

# Check for FlyingChairs dataset
echo ""
echo "Checking for FlyingChairs dataset..."
POSSIBLE_PATHS=(
    "/scratch/gpfs/as0714/FlyingChairs_release"
    "$HOME/data/flying_chairs"
    "./data/flying_chairs"
)

FOUND_DATA=false
for path in "${POSSIBLE_PATHS[@]}"; do
    if [ -d "$path" ]; then
        echo "Found data at: $path"
        
        # Check for flow files
        NUM_FLOWS=$(find "$path" -name "*_flow.flo" 2>/dev/null | wc -l)
        if [ "$NUM_FLOWS" -gt 0 ]; then
            echo "Found $NUM_FLOWS flow files"
            FOUND_DATA=true
            
            # Update config
            python -c "
import yaml
with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)
config['data']['root_dir'] = '$path'
with open('configs/default.yaml', 'w') as f:
    yaml.dump(config, f, default_flow_style=False)
print('Updated config with data path: $path')
"
            break
        fi
    fi
done

if [ "$FOUND_DATA" = false ]; then
    echo ""
    echo "WARNING: FlyingChairs dataset not found!"
    echo "Please download from: https://lmb.informatik.uni-freiburg.de/resources/datasets/FlyingChairs.en.html"
    echo "And extract to: /scratch/gpfs/as0714/FlyingChairs_release/"
    echo ""
    echo "Expected structure:"
    echo "  flying_chairs/"
    echo "  ├── data/"
    echo "  │   ├── 00001_img1.ppm"
    echo "  │   ├── 00001_img2.ppm"
    echo "  │   ├── 00001_flow.flo"
    echo "  │   └── ..."
    echo "  └── FlyingChairs_train_val.txt (optional)"
fi

# Run quick demo to verify everything works
echo ""
echo "Running quick demo to verify setup..."
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/demo_ot_cfm.py

echo ""
echo "============================================"
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Ensure FlyingChairs is at /scratch/gpfs/as0714/FlyingChairs_release/"
echo "2. Run quick test: sbatch scripts/slurm_test.sh"
echo "3. Start training: sbatch scripts/slurm_train.sh"
echo "============================================"

