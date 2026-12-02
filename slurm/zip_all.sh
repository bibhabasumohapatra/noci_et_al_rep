#!/bin/bash
#SBATCH --job-name=noci_zipall
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Zips the whole rank-collapse replication folder EXCEPT model checkpoints (*.pt, ~2.8 GB),
# the raw data/ dir (~0.5 GB; rebuild with data/prepare-iwslt14.sh), __pycache__ and earlier zips.
# usage (from noci_et_al_rep/):  sbatch slurm/zip_all.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python3 -I - <<'EOF'
import os, zipfile
out = "noci_rank_collapse_all_no_ckpt.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk("."):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not (root == "." and d == "data"))
        for f in sorted(files):
            p = os.path.normpath(os.path.join(root, f))
            if f.endswith((".pt", ".zip")):
                continue
            z.write(p, os.path.join("noci_rank_collapse", p)); n += 1
    z.write("data/prepare-iwslt14.sh", "noci_rank_collapse/data/prepare-iwslt14.sh"); n += 1
print(out, os.path.getsize(out), "bytes,", n, "files")
EOF
echo done
