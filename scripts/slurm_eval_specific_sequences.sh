#!/bin/bash
#SBATCH --job-name=eval_specific
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/eval_specific_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/eval_specific_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
#   # Evaluate CFM model on 3 specific sequences:
#   sbatch scripts/slurm_eval_specific_sequences.sh cfm
#
#   # Evaluate baseline (original 100 epochs) on 3 specific sequences:
#   sbatch scripts/slurm_eval_specific_sequences.sh baseline
#
#   # Evaluate both models on 3 specific sequences:
#   sbatch scripts/slurm_eval_specific_sequences.sh both

set -eo pipefail

MODEL_TYPE="${1:-cfm}"

# Project paths
PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
DATA_ROOT="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat"
CONFIG="${PROJECT_DIR}/configs/vimeo90k.yaml"
LOG_DIR="${PROJECT_DIR}/logs"

# Checkpoint paths
CHECKPOINTS_DIR="${PROJECT_DIR}/checkpoints"
CFM_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best_100_rev2.pth"  # Latest (rev2)
BASELINE_CKPT="${CHECKPOINTS_DIR}/vimeo_interp_cfm_best_100.pth"  # Original 100 epochs

# Output directory for results
RESULTS_DIR="${PROJECT_DIR}/results/evaluation"

# Specific sequences to evaluate (same 3 as used for predictions)
SEQUENCES=(
    "00004/0432"  # Red car
    "00031/0576"  # Fish
    "00072/0097"  # Stuffed animal
)

# Create directories
mkdir -p "${LOG_DIR}"
mkdir -p "${RESULTS_DIR}"

echo "============================================"
echo "Quantitative Evaluation - Specific Sequences"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Model type: ${MODEL_TYPE}"
echo "Sequences: ${SEQUENCES[*]}"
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

# Set working directory
cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

# Function to evaluate a single model
evaluate_model() {
    local model_type=$1
    local checkpoint=$2
    local job_id="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
    local output_file="${RESULTS_DIR}/${model_type}_metrics_specific_${job_id}.json"
    local log_file="${LOG_DIR}/eval_${model_type}_specific_${job_id}.log"
    
    echo ""
    echo "============================================"
    echo "Evaluating ${model_type} model on specific sequences..."
    echo "Checkpoint: ${checkpoint}"
    echo "Output: ${output_file}"
    echo "Log: ${log_file}"
    echo "============================================"
    
    if [ ! -f "${checkpoint}" ]; then
        echo "ERROR: Checkpoint not found: ${checkpoint}" >&2
        return 1
    fi
    
    echo "Starting evaluation at $(date)" | tee "${log_file}"
    
    # Build sequence arguments
    SEQ_ARGS=""
    for seq in "${SEQUENCES[@]}"; do
        SEQ_ARGS="${SEQ_ARGS} --sequences ${seq}"
    done
    
    python scripts/eval_both_models.py \
        --config "${CONFIG}" \
        --checkpoint "${checkpoint}" \
        --data_root "${DATA_ROOT}" \
        --model_type "${model_type}" \
        --output "${output_file}" \
        --split test \
        ${SEQ_ARGS} \
        --device cuda \
        --amp 2>&1 | tee -a "${log_file}"
    
    EXIT_CODE=${PIPESTATUS[0]}
    if [ ${EXIT_CODE} -ne 0 ]; then
        echo "ERROR: Evaluation failed with exit code ${EXIT_CODE}" >&2
        return ${EXIT_CODE}
    fi
    
    echo ""
    echo "✓ ${model_type} evaluation complete. Results saved to: ${output_file}"
    echo ""
}

# Evaluate based on model type
case "${MODEL_TYPE}" in
    cfm)
        evaluate_model "cfm" "${CFM_CKPT}"
        ;;
    baseline)
        evaluate_model "baseline" "${BASELINE_CKPT}"
        ;;
    both)
        echo "Evaluating both model versions on specific sequences..."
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
echo "============================================"

