#!/bin/bash
#SBATCH --job-name=noci_init
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Step-0 cosines, seeds 0-4, both archs, both alpha, all L -> results/init/init_cosines.jsonl
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python train.py --init_only
