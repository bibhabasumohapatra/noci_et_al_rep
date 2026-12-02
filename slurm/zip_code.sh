#!/bin/bash
#SBATCH --job-name=noci_zip
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
# Zips the code (no data/results/figures/papers/logs) of the Noci et al. rank-collapse replication.
# usage (from noci_et_al_rep/):  sbatch slurm/zip_code.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python3 -I - <<'EOF'
import glob, os, zipfile
files = sorted(glob.glob("*.py") + glob.glob("slurm/*.sh") + ["data/prepare-iwslt14.sh"]
               + [f for f in ("DATA_SOURCE.txt", "replicate.MD", "RESULTS_table.md") if os.path.exists(f)])
out = "noci_rank_collapse_code.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, os.path.join("noci_rank_collapse_code", f))
        print(f)
print(out, os.path.getsize(out), "bytes,", len(files), "files")
EOF
echo done
