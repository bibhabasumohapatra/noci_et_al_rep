#!/bin/bash
#SBATCH --job-name=noci_lin_init
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# EXTENSION: step-0 per-layer cosines, Taylor-2 linear attention, deep only, seeds 0-4 -> results_lin/init/
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python train.py --init_only --attn taylor2 --init_archs deep --out_dir results_lin
