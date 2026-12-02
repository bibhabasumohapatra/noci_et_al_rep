#!/bin/bash
#SBATCH --job-name=noci_smoke
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# 50 updates, L=2, both architectures; train.py asserts LOOPED has exactly one enc + one dec layer of params.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
for arch in deep looped; do
  python train.py --arch $arch --L 2 --alpha 1 --max_updates 50 --log_every 10 --out_dir results_smoke
done
grep -h params results_smoke/*/meta.json
