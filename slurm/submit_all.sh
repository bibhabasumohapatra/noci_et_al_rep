#!/bin/bash
# Submits the 16 training jobs + init check. Run from the project root.
set -euo pipefail
mkdir -p logs
for arch in deep looped; do
  for L in 6 8 12 24; do
    for alpha in 1 sqrtL; do
      sbatch --job-name=noci_${arch}_L${L}_a${alpha} slurm/job.sh $arch $L $alpha
    done
  done
done
sbatch slurm/init_check.sh
