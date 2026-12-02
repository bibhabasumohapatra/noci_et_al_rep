#!/bin/bash
#SBATCH --job-name=noci_plot
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Figures + RESULTS_table.md from results/ and results/init/. Needs matplotlib (in the noci env).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python plot.py
ls -l fig1_deep.png fig1_looped.png fig_init.png RESULTS_table.md
