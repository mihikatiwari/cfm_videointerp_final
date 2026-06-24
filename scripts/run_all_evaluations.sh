#!/bin/bash
# Convenience script to run all evaluation tasks
# Usage: bash scripts/run_all_evaluations.sh

PROJECT_DIR="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo_final_project"
DATA_ROOT="/scratch/gpfs/MZHASAN/graph_vector_topological_insulator/vimeo90k/vimeo_triplet/subset_10k_strat"
VIDEO_PATH="${PROJECT_DIR}/2025-12-07 18-53-29.mov"

echo "============================================"
echo "Running All Evaluation Tasks"
echo "============================================"
echo ""

# 1. Video Interpolation (12->24, 24->48, 30->60 fps)
echo "1. Submitting video interpolation jobs..."
echo "   - 12 fps -> 24 fps"
sbatch scripts/slurm_interpolate_project_video.sh 12 24

echo "   - 24 fps -> 48 fps"
sbatch scripts/slurm_interpolate_project_video.sh 24 48

echo "   - 30 fps -> 60 fps"
sbatch scripts/slurm_interpolate_project_video.sh 30 60

echo ""

# 2. Predict middle frames for specific sequences
echo "2. Submitting middle frame prediction jobs..."
echo "   - 00004/0432 (red car)"
sbatch scripts/slurm_predict_mid_frame.sh \
  "${DATA_ROOT}/sequences/00004/0432/im1.png" \
  "${DATA_ROOT}/sequences/00004/0432/im3.png" \
  "${PROJECT_DIR}/results/predictions/00004_0432_mid.png"

echo "   - 00031/0576 (fish)"
sbatch scripts/slurm_predict_mid_frame.sh \
  "${DATA_ROOT}/sequences/00031/0576/im1.png" \
  "${DATA_ROOT}/sequences/00031/0576/im3.png" \
  "${PROJECT_DIR}/results/predictions/00031_0576_mid.png"

echo "   - 00072/0097 (stuffed animal)"
sbatch scripts/slurm_predict_mid_frame.sh \
  "${DATA_ROOT}/sequences/00072/0097/im1.png" \
  "${DATA_ROOT}/sequences/00072/0097/im3.png" \
  "${PROJECT_DIR}/results/predictions/00072_0097_mid.png"

echo ""
echo "============================================"
echo "All jobs submitted!"
echo "============================================"
echo ""
echo "Check job status:"
echo "  squeue -u \$USER"
echo ""
echo "Results will be saved to:"
echo "  Videos: ${PROJECT_DIR}/results/video_interpolations/"
echo "  Predictions: ${PROJECT_DIR}/results/predictions/"
echo ""

