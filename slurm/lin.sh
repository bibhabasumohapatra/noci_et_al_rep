#!/bin/bash
#SBATCH --job-name=noci_lin
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch slurm/lin.sh <L> <alpha>     (alpha in 1 sqrtL invL)
# EXTENSION: deep post-LN, 2nd-order Taylor linear attention, Adam as in the paper, spectrum logged.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python train.py --arch deep --L "${1:?L}" --alpha "${2:?alpha}" --attn taylor2 --spectrum --out_dir results_lin
