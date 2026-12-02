#!/bin/bash
#SBATCH --job-name=noci_attn
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# DIAGNOSTIC: per-layer attention / FFN contributions on saved checkpoints (inference only).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python eval_attn.py
