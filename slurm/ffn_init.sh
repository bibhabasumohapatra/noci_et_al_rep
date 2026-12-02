#!/bin/bash
#SBATCH --job-name=noci_ffninit
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch slurm/ffn_init.sh <L> <alpha>
# Fidelity check: deep model with fairseq-style (nn.Linear default) FFN init.
# Instrumented (centred cosine, shared-mean ratio). Writes to results_ffninit/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
L="${1:?L}"
ALPHA="${2:?alpha}"
python train.py --arch deep --L "$L" --alpha "$ALPHA" --ffn_init fairseq --instrument --out_dir results_ffninit
