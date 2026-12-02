#!/bin/bash
#SBATCH --job-name=noci
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch slurm/job.sh <deep|looped> <L> <1|sqrtL>
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi -L
python train.py --arch "$1" --L "$2" --alpha "$3"
