#!/bin/bash
#SBATCH --job-name=compare_toflow
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/compare_toflow_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/compare_toflow_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Compare TOFlow predictions with ground truth for the 3 specific sequences
# Usage: sbatch scripts/compare_toflow_outputs.sh [toflow_output_dir]

set -e

TOFLOW_OUTPUT_DIR="${1:-/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/results/toflow_predictions}"
DATA_ROOT="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat"
OUTPUT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/results/toflow_comparisons"
PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
PYTOFLOW_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/pytoflow"
PYTOFLOW_EVAL_DIR="${PYTOFLOW_DIR}/evaluate"

# Setup environment
module purge
module load anaconda3/2024.2

if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

# Specific sequences
SEQUENCES=(
    "00004/0432"  # Red car
    "00031/0576"  # Fish
    "00072/0097"  # Stuffed animal
)

echo "============================================"
echo "Comparing TOFlow Outputs with Ground Truth"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "TOFlow output dir: ${TOFLOW_OUTPUT_DIR}"
echo "Pytoflow evaluate dir: ${PYTOFLOW_EVAL_DIR}"
echo "Ground truth root: ${DATA_ROOT}"
echo "Comparison output: ${OUTPUT_DIR}"
echo ""

# Check if TOFlow outputs exist
if [ ! -d "${TOFLOW_OUTPUT_DIR}" ] && [ ! -d "${PYTOFLOW_EVAL_DIR}" ]; then
    echo "WARNING: TOFlow output directories not found!" >&2
    echo "  Checked: ${TOFLOW_OUTPUT_DIR}" >&2
    echo "  Checked: ${PYTOFLOW_EVAL_DIR}" >&2
    echo "  Make sure TOFlow inference has been run first." >&2
    echo "" >&2
    echo "Run TOFlow inference with:" >&2
    echo "  sbatch scripts/slurm_toflow_specific_sequences.sh <checkpoint_path>" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

# Function to find TOFlow output file for a sequence
find_toflow_output() {
    local seq=$1
    local seq_name=$(echo "${seq}" | tr '/' '_')
    local seq_basename=$(basename "${seq}")
    local seq_dirname=$(dirname "${seq}")
    
    # Search in multiple possible locations
    local search_dirs=(
        "${TOFLOW_OUTPUT_DIR}"
        "${PYTOFLOW_EVAL_DIR}"
        "${PYTOFLOW_DIR}/evaluate"
    )
    
    # TOFlow typically outputs in directory structure: 00004/0432/ or similar
    # Look for the sequence directory structure first
    for search_dir in "${search_dirs[@]}"; do
        if [ ! -d "${search_dir}" ]; then
            continue
        fi
        
        # Try direct path: search_dir/00004/0432/
        local direct_path="${search_dir}/${seq}"
        if [ -d "${direct_path}" ]; then
            # Look for PNG files in this directory
            local found=$(find "${direct_path}" -name "*.png" -type f 2>/dev/null | head -1)
            if [ -n "${found}" ] && [ -f "${found}" ]; then
                echo "${found}"
                return 0
            fi
        fi
        
        # Try with sequences/ prefix
        local direct_path_seq="${search_dir}/sequences/${seq}"
        if [ -d "${direct_path_seq}" ]; then
            local found=$(find "${direct_path_seq}" -name "*.png" -type f 2>/dev/null | head -1)
            if [ -n "${found}" ] && [ -f "${found}" ]; then
                echo "${found}"
                return 0
            fi
        fi
        
        # Try recursive search for files matching sequence pattern
        local patterns=(
            "*${seq_name}*.png"
            "*${seq_basename}*.png"
            "*${seq}*.png"
        )
        
        for pattern in "${patterns[@]}"; do
            local found=$(find "${search_dir}" -path "*/${seq_dirname}/*" -name "${pattern}" -type f 2>/dev/null | head -1)
            if [ -n "${found}" ] && [ -f "${found}" ]; then
                echo "${found}"
                return 0
            fi
        done
        
        # Last resort: search recursively for any PNG in the sequence directory
        # TOFlow might output files with names like "im2.png" or "pred.png" in the sequence directory
        if [ -d "${search_dir}/${seq_dirname}" ]; then
            # First try to find files in the specific subdirectory (e.g., 00004/0432/)
            if [ -d "${search_dir}/${seq}" ]; then
                # Look for common TOFlow output names
                for output_name in "im2.png" "pred.png" "output.png" "interp.png" "*.png"; do
                    local found=$(find "${search_dir}/${seq}" -name "${output_name}" -type f 2>/dev/null | head -1)
                    if [ -n "${found}" ] && [ -f "${found}" ]; then
                        echo "${found}"
                        return 0
                    fi
                done
            fi
            
            # Search in the parent directory for files matching the sequence
            local found=$(find "${search_dir}/${seq_dirname}" -name "*.png" -type f 2>/dev/null | grep -i "${seq_basename}" | head -1)
            if [ -n "${found}" ] && [ -f "${found}" ]; then
                echo "${found}"
                return 0
            fi
        fi
    done
    
    # If not found, list available files in search directories
    echo "ERROR: Could not find TOFlow output for ${seq}" >&2
    echo "Searched in:" >&2
    for search_dir in "${search_dirs[@]}"; do
        if [ -d "${search_dir}" ]; then
            echo "  ${search_dir}:" >&2
            # Check if sequence directory exists
            if [ -d "${search_dir}/${seq}" ]; then
                echo "    Found directory ${seq}/, contents:" >&2
                ls -la "${search_dir}/${seq}" | head -10 >&2
                echo "    Looking for PNG files:" >&2
                find "${search_dir}/${seq}" -name "*.png" -type f 2>/dev/null | head -5 >&2
            elif [ -d "${search_dir}/${seq_dirname}" ]; then
                echo "    Found directory ${seq_dirname}/, contents:" >&2
                ls -la "${search_dir}/${seq_dirname}" | head -10 >&2
                echo "    Looking for subdirectory ${seq_basename}/:" >&2
                if [ -d "${search_dir}/${seq_dirname}/${seq_basename}" ]; then
                    ls -la "${search_dir}/${seq_dirname}/${seq_basename}" | head -10 >&2
                    find "${search_dir}/${seq_dirname}/${seq_basename}" -name "*.png" -type f 2>/dev/null | head -5 >&2
                fi
            else
                ls -la "${search_dir}" | head -10 >&2
            fi
        else
            echo "  ${search_dir} (does not exist)" >&2
        fi
    done
    return 1
}

# Compare each sequence
for seq in "${SEQUENCES[@]}"; do
    seq_name=$(echo "${seq}" | tr '/' '_')
    echo ""
    echo "Processing sequence: ${seq_name}..."
    
    # Find TOFlow output
    toflow_pred=$(find_toflow_output "${seq}")
    if [ $? -ne 0 ]; then
        echo "  Skipping ${seq_name} - TOFlow output not found"
        continue
    fi
    
    # Ground truth path
    gt_path="${DATA_ROOT}/${seq}/im2.png"
    if [ ! -f "${gt_path}" ]; then
        # Try with sequences/ subfolder
        gt_path="${DATA_ROOT}/sequences/${seq}/im2.png"
    fi
    
    if [ ! -f "${gt_path}" ]; then
        echo "  ERROR: Ground truth not found: ${gt_path}" >&2
        continue
    fi
    
    echo "  TOFlow prediction: ${toflow_pred}"
    echo "  Ground truth: ${gt_path}"
    
    # Run comparison directly (we're already in a SLURM job)
    echo "  Running comparison..."
    python scripts/compare_images.py \
        --predicted "${toflow_pred}" \
        --ground_truth "${gt_path}" \
        --output_dir "${OUTPUT_DIR}" \
        --name "toflow_${seq_name}" \
        --device cuda \
        --save_visualization
    
    echo "  ✓ Comparison complete for ${seq_name}"
done

echo ""
echo "============================================"
echo "All comparisons complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "============================================"

