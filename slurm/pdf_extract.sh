#!/bin/bash
#SBATCH --job-name=noci_pdf
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch slurm/pdf_extract.sh <pdf> <out_dir>
# Installs PyMuPDF into $WORK/.pytools (not the noci env), writes <out_dir>/text.txt and page PNGs.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
PDF="${1:?pdf path}"
OUT="${2:?out dir}"
PYT="$WORK/.pytools"
python -m pip install --quiet --target "$PYT" pymupdf
mkdir -p "$OUT"
PYTHONPATH="$PYT" python - "$PDF" "$OUT" <<'EOF'
import sys
import fitz
pdf, out = sys.argv[1], sys.argv[2]
doc = fitz.open(pdf)
with open(f"{out}/text.txt", "w") as f:
    for i, p in enumerate(doc):
        f.write(f"\n\n===== PAGE {i + 1} =====\n")
        f.write(p.get_text())
for i, p in enumerate(doc):
    p.get_pixmap(dpi=110).save(f"{out}/page_{i + 1:02d}.png")
print("pages", len(doc), flush=True)
EOF
