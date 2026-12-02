#!/bin/bash
#SBATCH --job-name=noci_prep
#SBATCH --partition=cpu-galvani
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# IWSLT'14 De-En with the unmodified fairseq prepare-iwslt14.sh (clones mosesdecoder + subword-nmt,
# downloads de-en.tgz). Needs internet + perl + git on the compute node.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
mkdir -p data && cd data
SCRIPT_URL=https://raw.githubusercontent.com/facebookresearch/fairseq/v0.12.2/examples/translation/prepare-iwslt14.sh
wget -q -O prepare-iwslt14.sh "$SCRIPT_URL"
bash prepare-iwslt14.sh
for f in train valid test; do wc -l iwslt14.tokenized.de-en/$f.de iwslt14.tokenized.de-en/$f.en; done
cat > ../DATA_SOURCE.txt <<EOF
data: http://dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz
preprocessing: $SCRIPT_URL (unmodified)
prepared: $(date -Is) on $(hostname), job $SLURM_JOB_ID
EOF
