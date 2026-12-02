#!/bin/bash
#SBATCH --job-name=noci_plot_ffninit
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
# fig_ffninit.png: deep L=12, Xavier vs fairseq FFN init.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python plot_ffninit.py
