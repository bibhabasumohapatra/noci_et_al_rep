#!/bin/bash
#SBATCH --job-name=noci_plot_instr
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
# DIAGNOSTIC figure: fig_instr.png from results_instr/ and results/deep_L6_asqrtL/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python plot_instr.py
