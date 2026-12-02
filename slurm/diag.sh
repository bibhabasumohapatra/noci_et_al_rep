#!/bin/bash
#SBATCH --job-name=noci_diag
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Paper-mismatch checks (no training): step-0 cosine with/without dropout on probe vs training batch,
# and target unigram entropy (nats + bits). -> results/diag/
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python train.py --diag
