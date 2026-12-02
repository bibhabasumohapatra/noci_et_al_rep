#!/bin/bash
#SBATCH --job-name=noci_cond
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# EXTENSION: init spectra + frozen-feature GD readout + correlation with training -> results_cond/, fig_cond.png
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python cond_init.py
