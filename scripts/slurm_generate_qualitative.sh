#!/bin/bash
#SBATCH --job-name=qual_comp
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/qual_comp_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/qual_comp_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=30:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
#   sbatch scripts/slurm_generate_qualitative.sh

set -eo pipefail

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
DATA_ROOT="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat"
CONFIG="${PROJECT_DIR}/configs/vimeo90k.yaml"
CHECKPOINTS_DIR="${PROJECT_DIR}/checkpoints"
# Use the latest CFM checkpoint (100 epochs, rev2)
CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best_100_rev2.pth"
# Fallback to older checkpoint if latest doesn't exist
if [ ! -f "${CFM_CKPT}" ]; then
    CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best.pth"
    echo "Warning: Using fallback CFM checkpoint: ${CFM_CKPT}"
fi
TOFLOW_CKPT="${CHECKPOINTS_DIR}/toflow_model.pth"  # Optional
OUTPUT_DIR="${PROJECT_DIR}/results/qualitative_comparisons"
LOG_DIR="${PROJECT_DIR}/logs"

# Create log directory
mkdir -p "${LOG_DIR}"

# Specific sequences mentioned in requirements
SEQUENCES=(
    "00004/0432"  # Red car
    "00031/0576"  # Fish
    "00072/0097"  # Stuffed animal
)

echo "============================================"
echo "Generating Qualitative Comparisons"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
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

cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

# Check if checkpoint exists
if [ ! -f "${CFM_CKPT}" ]; then
    echo "ERROR: CFM checkpoint not found: ${CFM_CKPT}" >&2
    exit 1
fi

# Check if config exists
if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: Config file not found: ${CONFIG}" >&2
    exit 1
fi

# Build sequence arguments
SEQ_ARGS=""
for seq in "${SEQUENCES[@]}"; do
    SEQ_ARGS="${SEQ_ARGS} --sequences ${seq}"
done

# Run generation with error handling
echo "Starting qualitative comparison generation..."
JOB_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_FILE="${LOG_DIR}/qual_comp_${JOB_ID}.log"

python scripts/generate_qualitative_comparisons.py \
    --config "${CONFIG}" \
    --checkpoint_cfm "${CFM_CKPT}" \
    ${TOFLOW_CKPT:+--checkpoint_toflow "${TOFLOW_CKPT}"} \
    --data_root "${DATA_ROOT}" \
    ${SEQ_ARGS} \
    --output_dir "${OUTPUT_DIR}" \
    --device cuda 2>&1 | tee "${LOG_FILE}"

EXIT_CODE=${PIPESTATUS[0]}
if [ ${EXIT_CODE} -ne 0 ]; then
    echo "ERROR: Script failed with exit code ${EXIT_CODE}" >&2
    echo "Check log file: ${LOG_FILE}" >&2
    exit ${EXIT_CODE}
fi

echo ""
echo "============================================"
echo "Qualitative comparisons complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "============================================"

