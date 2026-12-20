#!/bin/bash
#SBATCH --job-name=windgen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# One job = one GPU = one `python -m <module> <args>`, run from the repository root:
#   mkdir -p logs && CONTAINER=/path/to/image.sif sbatch slurm/job.sbatch b1.generate --years 2024 --n 4 --col F-eL
# Add your cluster's partition / account options on the command line. Without CONTAINER the python of the environment is used.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: sbatch slurm/job.sbatch <python module> [args...]"; exit 2; }
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [ -n "${CONTAINER:-}" ]; then
    singularity exec --nv "$CONTAINER" python -m "$@"
else
    python -m "$@"
fi
