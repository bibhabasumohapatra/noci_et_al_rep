#!/bin/bash
#SBATCH --job-name=noci_sgd
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch slurm/sgd.sh <L> <alpha> <lr> <max_updates> <warmup> <out_dir>
# EXTENSION: deep post-LN softmax, plain SGD (momentum 0), spectrum logged.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python train.py --arch deep --L "${1:?L}" --alpha "${2:?alpha}" --optim sgd --momentum 0 \
    --lr "${3:?lr}" --max_updates "${4:?steps}" --warmup "${5:?warmup}" --spectrum --out_dir "${6:?out_dir}"
