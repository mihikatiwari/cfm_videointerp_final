#!/bin/bash
#SBATCH --job-name=eval_models
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/eval_both_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/eval_both_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=15:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Usage:
#   # Evaluate CFM model (full test set):
#   sbatch scripts/slurm_eval_both_models.sh cfm
#
#   # Evaluate CFM model (first 1000 samples for quick test):
#   sbatch scripts/slurm_eval_both_models.sh cfm 1000
#
#   # Evaluate baseline model:
#   sbatch scripts/slurm_eval_both_models.sh baseline
#
#   # Evaluate both models (full test set):
#   sbatch scripts/slurm_eval_both_models.sh both
#
#   # Evaluate both models (first 1000 samples):
#   sbatch scripts/slurm_eval_both_models.sh both 1000

set -eo pipefail

MODEL_TYPE="${1:-cfm}"
MAX_SAMPLES="${2:-}"  # Optional: limit number of samples

# Project paths
PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
DATA_ROOT="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat"
CONFIG="${PROJECT_DIR}/configs/vimeo90k.yaml"
LOG_DIR="${PROJECT_DIR}/logs"

# Checkpoint paths
CHECKPOINTS_DIR="${PROJECT_DIR}/checkpoints"
# Compare two versions of CFM model: original 100 epochs vs rev2
CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best_100_rev2.pth"  # Latest (rev2)
BASELINE_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best_100.pth"  # Original 100 epochs
# Note: "baseline" here refers to the earlier CFM version, not a different model type

# Output directory for results
RESULTS_DIR="${PROJECT_DIR}/results/evaluation"

# Create directories
mkdir -p "${LOG_DIR}"
mkdir -p "${RESULTS_DIR}"

echo "============================================"
echo "Quantitative Evaluation - Both Models"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Node: ${SLURM_NODELIST:-N/A}"
echo "Start time: $(date)"
echo "Project dir: ${PROJECT_DIR}"
echo "Data root: ${DATA_ROOT}"
echo "Model type: ${MODEL_TYPE}"
if [ -n "${MAX_SAMPLES}" ]; then
    echo "Max samples: ${MAX_SAMPLES} (limited)"
else
    echo "Max samples: ALL (full test set)"
fi
echo "============================================"

# Load modules
module purge
module load anaconda3/2024.2

# Activate conda environment
if conda info --envs | grep -q '^topological_ml'; then
    source activate topological_ml
else
    echo "ERROR: conda env 'topological_ml' not found." >&2
    exit 1
fi

# Validate paths
if [ ! -d "${PROJECT_DIR}" ]; then
    echo "ERROR: Project directory not found: ${PROJECT_DIR}" >&2
    exit 1
fi

if [ ! -d "${DATA_ROOT}" ]; then
    echo "ERROR: Data root not found: ${DATA_ROOT}" >&2
    exit 1
fi

if [ ! -f "${CONFIG}" ]; then
    echo "ERROR: Config file not found: ${CONFIG}" >&2
    exit 1
fi

# Set working directory
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# Print environment info
echo "Environment Info:"
echo "  Python: $(which python)"
echo "  Python version: $(python --version)"
echo "  Working directory: $(pwd)"
echo "  PYTHONPATH: ${PYTHONPATH}"
echo ""

# Function to evaluate a single model
evaluate_model() {
    local model_type=$1
    local checkpoint=$2
    local job_id="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
    local output_file="${RESULTS_DIR}/${model_type}_metrics_${job_id}.json"
    local log_file="${LOG_DIR}/eval_${model_type}_${job_id}.log"
    
    echo ""
    echo "============================================"
    echo "Evaluating ${model_type} model..."
    echo "Checkpoint: ${checkpoint}"
    echo "Output: ${output_file}"
    echo "Log: ${log_file}"
    echo "============================================"
    
    if [ ! -f "${checkpoint}" ]; then
        echo "ERROR: Checkpoint not found: ${checkpoint}" >&2
        echo "ERROR: Checkpoint not found: ${checkpoint}" >> "${log_file}"
        echo ""
        echo "Available checkpoints in ${CHECKPOINTS_DIR}:" | tee -a "${log_file}"
        ls -lh "${CHECKPOINTS_DIR}"/*.pth 2>/dev/null | tee -a "${log_file}" || echo "  (none found)" | tee -a "${log_file}"
        return 1
    fi
    
    # Verify checkpoint file is different from other checkpoints
    echo "Checkpoint info:" | tee -a "${log_file}"
    echo "  Path: ${checkpoint}" | tee -a "${log_file}"
    echo "  Size: $(du -h "${checkpoint}" | cut -f1)" | tee -a "${log_file}"
    echo "  Size (bytes): $(stat -c %s "${checkpoint}" 2>/dev/null || stat -f %z "${checkpoint}")" | tee -a "${log_file}"
    echo "  Modified: $(stat -c %y "${checkpoint}" 2>/dev/null || stat -f "%Sm" "${checkpoint}")" | tee -a "${log_file}"
    
    # Check if this checkpoint is the same as another one
    if [ "${model_type}" == "baseline" ] && [ -f "${CFM_CKPT}" ]; then
        cfm_size=$(stat -c %s "${CFM_CKPT}" 2>/dev/null || stat -f %z "${CFM_CKPT}")
        base_size=$(stat -c %s "${checkpoint}" 2>/dev/null || stat -f %z "${checkpoint}")
        if [ "${cfm_size}" == "${base_size}" ]; then
            echo "WARNING: Original 100 epoch checkpoint has same size as rev2 checkpoint!" | tee -a "${log_file}"
            echo "  Rev2: ${CFM_CKPT} (${cfm_size} bytes)" | tee -a "${log_file}"
            echo "  Original: ${checkpoint} (${base_size} bytes)" | tee -a "${log_file}"
            echo "  They might be the same file!" | tee -a "${log_file}"
        fi
        if [ "${CFM_CKPT}" == "${checkpoint}" ]; then
            echo "ERROR: Original and rev2 checkpoints are the SAME FILE!" | tee -a "${log_file}"
            return 1
        fi
    fi
    
    if [ ! -f "${CONFIG}" ]; then
        echo "ERROR: Config file not found: ${CONFIG}" >&2
        echo "ERROR: Config file not found: ${CONFIG}" >> "${log_file}"
        return 1
    fi
    
    echo "Starting evaluation at $(date)" | tee -a "${log_file}"
    
    python scripts/eval_both_models.py \
        --config "${CONFIG}" \
        --checkpoint "${checkpoint}" \
        --data_root "${DATA_ROOT}" \
        --model_type "${model_type}" \
        --output "${output_file}" \
        --split test \
        ${MAX_SAMPLES:+--max_samples ${MAX_SAMPLES}} \
        --device cuda \
        --amp 2>&1 | tee -a "${log_file}"
    
    EXIT_CODE=${PIPESTATUS[0]}
    if [ ${EXIT_CODE} -ne 0 ]; then
        echo "ERROR: Evaluation failed with exit code ${EXIT_CODE}" >&2
        echo "ERROR: Evaluation failed with exit code ${EXIT_CODE}" >> "${log_file}"
        return ${EXIT_CODE}
    fi
    
    echo ""
    echo "✓ ${model_type} evaluation complete. Results saved to: ${output_file}"
    echo "✓ Log saved to: ${log_file}"
    echo ""
}

# Evaluate based on model type
# Note: "cfm" = latest rev2 version, "baseline" = original 100 epoch version
case "${MODEL_TYPE}" in
    cfm)
        echo "Evaluating CFM model (rev2 - latest)..."
        evaluate_model "cfm" "${CFM_CKPT}"
        ;;
    baseline)
        echo "Evaluating CFM model (original 100 epochs)..."
        evaluate_model "baseline" "${BASELINE_CKPT}"
        ;;
    both)
        echo "Evaluating both CFM model versions sequentially..."
        echo "  1. Original 100 epochs: ${BASELINE_CKPT}"
        echo "  2. Rev2 (latest): ${CFM_CKPT}"
        echo ""
        evaluate_model "baseline" "${BASELINE_CKPT}"
        evaluate_model "cfm" "${CFM_CKPT}"
        echo ""
        echo "Both evaluations complete!"
        ;;
    *)
        echo "ERROR: Invalid model type '${MODEL_TYPE}'. Use 'cfm', 'baseline', or 'both'." >&2
        exit 1
        ;;
esac

echo ""
echo "============================================"
echo "Evaluation completed at: $(date)"
echo "Results directory: ${RESULTS_DIR}"
echo "Logs directory: ${LOG_DIR}"
echo "============================================"

