#!/bin/bash
#SBATCH --job-name=noci_setup
#SBATCH --partition=a100-galvani
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# One-off: conda env $WORK/.conda/noci with torch, numpy, matplotlib (Galvani: install on a compute node).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV="${WORK:?WORK not set}/.conda/noci"
command -v conda >/dev/null || { echo "conda not on PATH"; exit 1; }
which conda
eval "$(conda shell.bash hook)"
[ -d "$ENV" ] || conda create -y -p "$ENV" python=3.11
conda activate "$ENV"
pip install --no-input torch numpy matplotlib
python -c "import torch, numpy, matplotlib; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
which perl git wget
