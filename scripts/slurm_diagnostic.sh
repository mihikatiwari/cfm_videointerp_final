#!/bin/bash
#SBATCH --job-name=otcfm_diag
#SBATCH --output=/scratch/gpfs/as0714/finalproject/logs/diagnostic_%j.out
#SBATCH --error=/scratch/gpfs/as0714/finalproject/logs/diagnostic_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH --mail-user=as0714@princeton.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Diagnostic script to check Della environment
# Run this before submitting training jobs

echo "============================================"
echo "OT-CFM Environment Diagnostic (SLURM)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "============================================"

# Navigate to project directory
cd /scratch/gpfs/as0714/finalproject 2>/dev/null || {
    echo "❌ Cannot access project directory: /scratch/gpfs/as0714/finalproject"
    echo "Available in /scratch/gpfs/as0714/:"
    ls -la /scratch/gpfs/as0714/ 2>/dev/null || echo "Cannot list directory"
    exit 1
}

# Run diagnostic
./scripts/diagnostic.sh

echo "============================================"
echo "Diagnostic job completed at: $(date)"
echo "============================================"
