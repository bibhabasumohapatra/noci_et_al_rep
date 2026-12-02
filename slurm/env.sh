# Sourced by every SLURM job: activate the env created by slurm/setup_env.sh.
set +u
eval "$(conda shell.bash hook)"
conda activate "${WORK:?WORK not set}/.conda/noci"
set -u
