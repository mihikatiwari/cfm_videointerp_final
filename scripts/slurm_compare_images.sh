#!/bin/bash
#SBATCH --job-name=compare_img
#SBATCH --output=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/compare_img_%j.out
#SBATCH --error=/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project/logs/compare_img_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=FAIL

# Usage:
#   sbatch scripts/slurm_compare_images.sh \
#     <predicted_image> \
#     <ground_truth_image> \
#     [comparison_name] \
#     [--save_visualization]

set -eo pipefail

PREDICTED="${1:?predicted image path required}"
GROUND_TRUTH="${2:?ground truth image path required}"
NAME="${3:-comparison}"
SAVE_VIS="${4:-}"

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
OUTPUT_DIR="${PROJECT_DIR}/results/comparisons"

echo "============================================"
echo "Image Comparison"
echo "============================================"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Predicted: ${PREDICTED}"
echo "Ground Truth: ${GROUND_TRUTH}"
echo "Output name: ${NAME}"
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

# Check if files exist
if [ ! -f "${PREDICTED}" ]; then
    echo "ERROR: Predicted image not found: ${PREDICTED}" >&2
    exit 1
fi

if [ ! -f "${GROUND_TRUTH}" ]; then
    echo "ERROR: Ground truth image not found: ${GROUND_TRUTH}" >&2
    exit 1
fi

# Run comparison
python scripts/compare_images.py \
    --predicted "${PREDICTED}" \
    --ground_truth "${GROUND_TRUTH}" \
    --output_dir "${OUTPUT_DIR}" \
    --name "${NAME}" \
    --device cuda \
    ${SAVE_VIS}

echo ""
echo "============================================"
echo "Comparison complete!"
echo "Results saved to: ${OUTPUT_DIR}/${NAME}_metrics.json"
echo "============================================"

