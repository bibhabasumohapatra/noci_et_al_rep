#!/bin/bash
#SBATCH --job-name=noci_plot_all
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Final extension figures + results_all.json
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python plot_all.py
