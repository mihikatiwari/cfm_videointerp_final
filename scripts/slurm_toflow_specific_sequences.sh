#!/bin/bash
#SBATCH --job-name=toflow_specific
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/toflow_specific_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/toflow_specific_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
#   sbatch scripts/slurm_toflow_specific_sequences.sh \
#     <checkpoint_path> \
#     <output_dir>

set -eo pipefail

CKPT="${1:?checkpoint path required}"
OUTPUT_DIR="${2:-/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/results/toflow_predictions}"

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
DATA_ROOT="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat"
PYTOFLOW_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/pytoflow"

# Specific sequences to evaluate (same 3 as used for CFM)
SEQUENCES=(
    "00004/0432"  # Red car
    "00031/0576"  # Fish
    "00072/0097"  # Stuffed animal
)

echo "============================================"
echo "TOFlow Inference - Specific Sequences"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Checkpoint: ${CKPT}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Sequences: ${SEQUENCES[*]}"
echo "============================================"

module purge
module load anaconda3/2024.2

if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

# Check if checkpoint exists
if [ ! -f "${CKPT}" ]; then
    echo "ERROR: Checkpoint not found: ${CKPT}" >&2
    exit 1
fi

# Check if pytoflow directory exists
if [ ! -d "${PYTOFLOW_DIR}" ]; then
    echo "ERROR: Pytoflow directory not found: ${PYTOFLOW_DIR}" >&2
    exit 1
fi

cd "${PYTOFLOW_DIR}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Check checkpoint format and extract model state dict if needed
echo "Checking checkpoint format..."
CHECKPOINT_TEMP=$(mktemp)
python3 << EOF
import torch
import sys

checkpoint_path = "${CKPT}"
output_path = "${CHECKPOINT_TEMP}"

try:
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    
    # Check if it's a full training checkpoint with net_state_dict
    if 'net_state_dict' in ckpt:
        print("Checkpoint contains 'net_state_dict', extracting...")
        model_state = ckpt['net_state_dict']
        torch.save(model_state, output_path)
        print(f"Extracted model state dict saved to: {output_path}")
    elif 'model_state_dict' in ckpt:
        print("Checkpoint contains 'model_state_dict', extracting...")
        model_state = ckpt['model_state_dict']
        torch.save(model_state, output_path)
        print(f"Extracted model state dict saved to: {output_path}")
    else:
        # Assume it's already a state dict
        print("Checkpoint appears to be a state dict, using directly...")
        torch.save(ckpt, output_path)
        print(f"Using checkpoint as-is: {output_path}")
except Exception as e:
    print(f"Error processing checkpoint: {e}", file=sys.stderr)
    sys.exit(1)
EOF

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to process checkpoint" >&2
    exit 1
fi

# Use the processed checkpoint
PROCESSED_CKPT="${CHECKPOINT_TEMP}"

# Create a temporary testlist with only our sequences
TMP_TESTLIST=$(mktemp)
for seq in "${SEQUENCES[@]}"; do
    echo "${seq}" >> "${TMP_TESTLIST}"
done

echo "Created temporary testlist with ${#SEQUENCES[@]} sequences:"
cat "${TMP_TESTLIST}"
echo ""

# Run TOFlow inference with processed checkpoint
echo "Running TOFlow inference..."
python evaluate.py \
  --task interp \
  --dataDir "${DATA_ROOT}" \
  --pathlist "${TMP_TESTLIST}" \
  --model "${PROCESSED_CKPT}" \
  --gpuID 0

# Clean up temp files
rm -f "${TMP_TESTLIST}" "${CHECKPOINT_TEMP}"

# TOFlow outputs to ./evaluate/ directory relative to pytoflow
# Copy outputs to our output directory
PYTOFLOW_OUTPUT="${PYTOFLOW_DIR}/evaluate"
if [ -d "${PYTOFLOW_OUTPUT}" ]; then
    echo ""
    echo "Copying TOFlow outputs to ${OUTPUT_DIR}..."
    cp -r "${PYTOFLOW_OUTPUT}"/* "${OUTPUT_DIR}/" 2>/dev/null || true
    
    # Also try to find and copy specific sequence outputs
    for seq in "${SEQUENCES[@]}"; do
        seq_name=$(echo "${seq}" | tr '/' '_')
        # Look for output files matching this sequence
        find "${PYTOFLOW_OUTPUT}" -name "*${seq_name}*" -o -name "*$(basename ${seq})*" 2>/dev/null | while read file; do
            if [ -f "${file}" ]; then
                cp "${file}" "${OUTPUT_DIR}/toflow_${seq_name}_$(basename ${file})"
            fi
        done
    done
fi

# Clean up temp file
rm -f "${TMP_TESTLIST}"

echo ""
echo "============================================"
echo "TOFlow inference complete!"
echo "Outputs saved to: ${OUTPUT_DIR}"
echo "============================================"

