#!/bin/bash
#SBATCH --job-name=noci_instr
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# DIAGNOSTIC rerun of deep L6 alpha=1/sqrtL with extra stats and checkpoints.
# Writes to results_instr/ so the main results/ are not touched.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python train.py --arch deep --L 6 --alpha sqrtL --instrument --out_dir results_instr
